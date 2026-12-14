# SPDX-License-Identifier: MIT-0
"""Tests for cli/refrakt_nvfiles.py (refrakt nvidia-files) and its Frame Warp hook.
Only synthetic PE files built here are used (no NVIDIA file is in the repo or read); everything
runs under a temporary HOME with a fake Steam root, no driver folder and a test sources file."""
import contextlib
import importlib.util
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

_DIR = Path(__file__).resolve().parent.parent

_MODULE_TMP = tempfile.TemporaryDirectory()
os.environ.update(HOME=_MODULE_TMP.name, XDG_CACHE_HOME=os.path.join(_MODULE_TMP.name, ".cache"),
                  XDG_DATA_HOME=os.path.join(_MODULE_TMP.name, ".local/share"),
                  REFRAKT_NVIDIA_DRIVER_DIRS="", REFRAKT_GPU_VENDOR="nvidia")
os.environ.pop("REFRAKT_NVIDIA_STORE", None)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, _DIR / file)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


R = _load("refrakt_cli_nvfiles", "refrakt.py")
N = R._nvfiles_module()
FW = R._framewarp_module()


# ---- synthetic PE with a version resource ---------------------------------------------------

def _pad4(b: bytes) -> bytes:
    return b + b"\0" * (-len(b) % 4)


def _node(key: str, value: bytes = b"", wtype: int = 0, children: list[bytes] = (), vlen: int | None = None) -> bytes:
    body = _pad4(struct.pack("<HHH", 0, 0, 0) + key.encode("utf-16-le") + b"\0\0")
    body = _pad4(body + value) if value else body
    for c in children:
        body = _pad4(body + c)
    vl = len(value) if vlen is None else vlen
    return struct.pack("<HHH", len(body), vl, wtype) + body[6:]


def version_blob(version: tuple, description: str = "Test runtime") -> bytes:
    a, b, c, d = version
    fixed = struct.pack("<13I", 0xFEEF04BD, 0x10000, (a << 16) | b, (c << 16) | d,
                        (a << 16) | b, (c << 16) | d, 0x3F, 0, 4, 2, 0, 0, 0)
    sval = (description + "\0").encode("utf-16-le")
    s = _node("FileDescription", sval, 1, vlen=len(description) + 1)
    v = ".".join(map(str, version)) + "\0"
    fv = _node("FileVersion", v.encode("utf-16-le"), 1, vlen=len(v))
    table = _node("040904b0", b"", 1, [s, fv])
    sfi = _node("StringFileInfo", b"", 1, [table])
    return _node("VS_VERSION_INFO", fixed, 0, [sfi])


def make_pe(path: Path, version: tuple | None = (310, 7, 0, 0), description: str = "Test runtime",
            pad: int = 0) -> Path:
    """A minimal PE32+ (x64) with one .rsrc section holding RT_VERSION (or no resources)."""
    rva, raw = 0x1000, 0x200
    rsrc = b""
    if version is not None:
        blob = version_blob(version, description)
        rsrc = (struct.pack("<IIHHHH", 0, 0, 0, 0, 0, 1) + struct.pack("<II", 16, 0x80000000 | 0x18)
                + struct.pack("<IIHHHH", 0, 0, 0, 0, 0, 1) + struct.pack("<II", 1, 0x80000000 | 0x30)
                + struct.pack("<IIHHHH", 0, 0, 0, 0, 0, 1) + struct.pack("<II", 0x409, 0x48)
                + struct.pack("<IIII", rva + 0x58, len(blob), 0, 0))
        rsrc = rsrc + b"\0" * (0x58 - len(rsrc)) + blob
    rsrc += b"\0" * pad
    rsrc = rsrc + b"\0" * (-len(rsrc) % 0x200) if rsrc else b"\0" * 0x200
    dos = b"MZ" + b"\0" * 58 + struct.pack("<I", 0x40)
    coff = b"PE\0\0" + struct.pack("<HHIIIHH", 0x8664, 1, 0, 0, 0, 240, 0x2022)
    opt = bytearray(240)
    struct.pack_into("<H", opt, 0, 0x20B)
    struct.pack_into("<I", opt, 108, 16)
    if version is not None:
        struct.pack_into("<II", opt, 112 + 16, rva, len(rsrc))
    sec = b".rsrc\0\0\0" + struct.pack("<IIII", len(rsrc), rva, len(rsrc), raw) + b"\0" * 16
    hdr = dos + coff + bytes(opt) + sec
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hdr + b"\0" * (raw - len(hdr)) + rsrc)
    return path


# ---- fixtures ------------------------------------------------------------------------------

SOURCES = {
    "min_recommended": {"dlssnr": {"version": "310.9.16.0", "reason": "are about 2x faster"}},
    "components": {
        "latewarp": [{"name": "AC Shooter", "steam_appid": 1, "single_player": False, "anti_cheat": "EAC"}],
        "dlssnr": [{"name": "AC Online", "steam_appid": 2, "single_player": False, "anti_cheat": "EAC"},
                   {"name": "Quiet Wizard", "steam_appid": 3, "single_player": True, "anti_cheat": None}],
    },
}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.home = t / "home"
        self.store = t / "store"
        src = t / "sources.json"
        src.write_text(json.dumps(SOURCES))
        self.env = {"HOME": str(self.home), "XDG_DATA_HOME": str(self.home / ".local/share"),
                    "REFRAKT_NVIDIA_STORE": str(self.store), "REFRAKT_NVIDIA_SOURCES": str(src),
                    "REFRAKT_STEAM_ROOT": str(t / "steam"), "REFRAKT_NVIDIA_DRIVER_DIRS": ""}
        self.old = {k: os.environ.get(k) for k in self.env}
        os.environ.update(self.env)
        # Steam root + a second library listed in libraryfolders.vdf
        self.lib1, self.lib2 = t / "steam", t / "lib2"
        for lib in (self.lib1, self.lib2):
            (lib / "steamapps/common").mkdir(parents=True)
        (self.lib1 / "steamapps/libraryfolders.vdf").write_text(
            '"libraryfolders"\n{\n "0"\n {\n  "path" "%s"\n }\n "1"\n {\n  "path" "%s"\n }\n}\n'
            % (self.lib1, self.lib2))
        self.add_game(self.lib1, 100, "Old Game", "OldGame")
        self.add_game(self.lib2, 200, "New Game", "NewGame")

    def tearDown(self):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def add_game(self, lib: Path, appid: int, name: str, inst: str) -> Path:
        (lib / f"steamapps/appmanifest_{appid}.acf").write_text(
            '"AppState"\n{\n "appid" "%d"\n "name" "%s"\n "installdir" "%s"\n "StateFlags" "4"\n}\n'
            % (appid, name, inst))
        d = lib / "steamapps/common" / inst
        d.mkdir(parents=True, exist_ok=True)
        return d


class PeVersion(Base):
    def test_reads_fixed_version_and_strings(self):
        p = make_pe(Path(self.tmp.name) / "a.dll", (310, 9, 16, 0), "NVIDIA DLSSNR")
        v = N.pe_version(p)
        self.assertEqual(v["version"], "310.9.16.0")
        self.assertEqual(v["tuple"], (310, 9, 16, 0))
        self.assertEqual(v["description"], "NVIDIA DLSSNR")
        self.assertEqual(v["machine"], "x64")

    def test_not_pe_and_no_resource(self):
        bad = Path(self.tmp.name) / "bad.dll"
        bad.write_bytes(b"hello world" * 10)
        self.assertIsNone(N.pe_version(bad))
        self.assertIsNone(N.pe_version(make_pe(Path(self.tmp.name) / "nores.dll", None)))
        self.assertIsNone(N.pe_version(Path(self.tmp.name) / "missing.dll"))
        trunc = Path(self.tmp.name) / "trunc.dll"
        trunc.write_bytes(make_pe(Path(self.tmp.name) / "t.dll").read_bytes()[:300])
        self.assertIsNone(N.pe_version(trunc))

    def test_vtuple(self):
        self.assertEqual(N.vtuple("310.7.0"), (310, 7, 0, 0))
        self.assertGreater(N.vtuple("310.10.0.0"), N.vtuple("310.9.16.0"))
        self.assertEqual(N.vtuple(None), ())


class Discovery(Base):
    def test_libraries_and_newest(self):
        old = self.lib1 / "steamapps/common/OldGame"
        new = self.lib2 / "steamapps/common/NewGame/Engine/Plugins/Win64"
        make_pe(old / "nvngx_dlss.dll", (310, 1, 0, 0))
        make_pe(new / "NVNGX_DLSS.DLL", (310, 9, 1, 0))
        make_pe(new / "nvngx_latewarp.dll", (310, 7, 0, 0))
        make_pe(new / "sl.interposer.dll", (2, 14, 1, 0))
        make_pe(new / "sl.dlss.dll", (2, 14, 1, 0))
        (new / "unrelated.dll").write_bytes(b"x")
        dirs = N.steam_game_dirs()
        self.assertEqual({(d["name"], d["steam_appid"]) for d in dirs}, {("Old Game", 100), ("New Game", 200)})
        best = N.newest(N.scan_locations(N.all_locations()))
        self.assertEqual(best["dlss"]["version"], "310.9.1.0")
        self.assertEqual(best["dlss"]["game"], "New Game")
        self.assertEqual(best["dlss"]["steam_appid"], 200)
        self.assertEqual(best["latewarp"]["version"], "310.7.0.0")
        self.assertEqual(sorted(c["file"] for c in best["streamline"]["set"]), ["sl.dlss.dll", "sl.interposer.dll"])
        self.assertNotIn("dlssnr", best)

    def test_downloads_one_level_deep(self):
        """~/Downloads and its direct subfolders (~/Downloads/streamline/nvngx_dlssnr.dll), no deeper."""
        old_cfg = os.environ.get("XDG_CONFIG_HOME")
        os.environ["XDG_CONFIG_HOME"] = str(self.home / ".config")
        try:
            dl = self.home / "Downloads"
            make_pe(dl / "streamline/nvngx_dlssnr.dll", (310, 9, 16, 0))
            make_pe(dl / "nvngx_latewarp.dll", (310, 7, 0, 0))
            make_pe(dl / "a/b/nvngx_dlss.dll", (399, 0, 0, 0))  # two levels down: not scanned
            best = N.newest(N.scan_locations(N.all_locations()))
            self.assertEqual(best["dlssnr"]["version"], "310.9.16.0")
            self.assertEqual(best["dlssnr"]["game"], "your Downloads folder")
            self.assertEqual(best["dlssnr"]["source"], "user")
            self.assertIn("latewarp", best)
            self.assertNotIn("dlss", best)
            # XDG_DOWNLOAD_DIR is honoured
            (self.home / ".config").mkdir(parents=True, exist_ok=True)
            (self.home / ".config/user-dirs.dirs").write_text('XDG_DOWNLOAD_DIR="$HOME/Telechargements"\n')
            self.assertEqual(N.downloads_dir(), self.home / "Telechargements")
        finally:
            if old_cfg is None:
                os.environ.pop("XDG_CONFIG_HOME", None)
            else:
                os.environ["XDG_CONFIG_HOME"] = old_cfg

    def test_user_folder_wins_tie(self):
        make_pe(self.lib1 / "steamapps/common/OldGame/nvngx_latewarp.dll", (310, 7, 0, 0))
        make_pe(N.framewarp_files_dir() / "nvngx_latewarp.dll", (310, 7, 0, 0))
        best = N.newest(N.scan_locations(N.all_locations()))
        self.assertEqual(best["latewarp"]["source"], "user")


class Store(Base):
    def test_get_copies_with_manifest_and_leaves_game_alone(self):
        src = make_pe(self.lib2 / "steamapps/common/NewGame/nvngx_latewarp.dll", (310, 7, 0, 0), pad=4096)
        before = (src.read_bytes(), src.stat().st_mtime_ns)
        game_before = sorted(os.listdir(src.parent))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(R.main(["nvidia-files", "get", "framewarp"]), 0)
        self.assertIn("copied", out.getvalue())
        d = self.store / "latewarp/310.7.0.0"
        m = json.loads((d / "manifest.json").read_text())
        self.assertEqual(m["version"], "310.7.0.0")
        self.assertEqual(m["files"]["nvngx_latewarp.dll"], N.sha256(src))
        self.assertEqual(m["source"]["steam_appid"], 200)
        self.assertEqual((src.read_bytes(), src.stat().st_mtime_ns), before)
        self.assertEqual(sorted(os.listdir(src.parent)), game_before)
        self.assertFalse(list(d.glob("*.part")))
        self.assertEqual(N.store_newest_file("latewarp"), d / "nvngx_latewarp.dll")
        self.assertEqual(N.verify_entry(N.store_entries("latewarp")[0]), [])
        # again: nothing new
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            R.main(["nvidia-files", "get", "latewarp"])
        self.assertIn("already in the store", out.getvalue())
        # corrupt the copy: verify reports it
        (d / "nvngx_latewarp.dll").write_bytes(b"broken")
        self.assertEqual(N.verify_entry(N.store_entries("latewarp")[0]), ["nvngx_latewarp.dll"])

    def test_get_missing_prints_needs_message(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = R.main(["nvidia-files", "get", "dlss5"])
        self.assertEqual(rc, 1)
        text = out.getvalue()
        self.assertIn("DLSS 5 Neural Rendering needs nvngx_dlssnr.dll", text)
        self.assertIn(str(Path("inbox")), text)
        self.assertIn("Quiet Wizard", text)
        self.assertNotIn("AC Online", text)  # anti-cheat game not suggested when a clean one exists
        self.assertFalse(self.store.joinpath("dlssnr").exists())

    def test_get_from_file_and_streamline_set(self):
        f = make_pe(Path(self.tmp.name) / "drop/nvngx_dlssnr.dll", (310, 9, 16, 0))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(R.main(["nvidia-files", "get", "dlssnr", "--from", str(f)]), 0)
        self.assertTrue((self.store / "dlssnr/310.9.16.0/nvngx_dlssnr.dll").is_file())
        g = self.lib1 / "steamapps/common/OldGame/bin"
        make_pe(g / "sl.interposer.dll", (2, 14, 1, 0))
        make_pe(g / "sl.common.dll", (2, 14, 1, 0))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(R.main(["nvidia-files", "get", "streamline"]), 0)
        m = N.store_entries("streamline")[0]
        self.assertEqual(sorted(m["files"]), ["sl.common.dll", "sl.interposer.dll"])

    def test_framewarp_uses_store(self):
        files = Path(self.tmp.name) / "fwfiles"
        files.mkdir()
        found, missing = FW.find_sources(files)
        self.assertTrue(any(s.startswith("nvngx_latewarp.dll") for s in missing))
        make_pe(self.lib1 / "steamapps/common/OldGame/nvngx_latewarp.dll", (310, 7, 0, 0))
        with contextlib.redirect_stdout(io.StringIO()):
            R.main(["nvidia-files", "get", "latewarp"])
        found, missing = FW.find_sources(files)
        self.assertEqual(found["nvngx_latewarp.dll"], self.store / "latewarp/310.7.0.0/nvngx_latewarp.dll")
        # the user's files folder still wins
        own = make_pe(files / "nvngx_latewarp.dll", (310, 6, 0, 0))
        self.assertEqual(FW.find_sources(files)[0]["nvngx_latewarp.dll"], own)


class Warnings(Base):
    def test_min_recommended(self):
        db = SOURCES
        newer = {"version": "310.9.16.0", "game": "Quiet Wizard"}
        w = N.outdated_warning("dlssnr", "310.8.0.0", "AC Online", newer, db)
        self.assertIn("DLSS 5 Neural Rendering 310.8.0.0 in AC Online is outdated", w)
        self.assertIn("versions >= 310.9.16.0 are about 2x faster", w)
        self.assertIn("Newer copy: Quiet Wizard has 310.9.16.0", w)
        w = N.outdated_warning("dlssnr", "310.8.0.0", "AC Online", {"version": "310.8.0.0", "game": "AC Online"}, db)
        self.assertIn("update the game", w)
        self.assertIsNone(N.outdated_warning("dlssnr", "310.9.16.0", "x", newer, db))
        self.assertIsNone(N.outdated_warning("dlssnr", "310.10.0.0", "x", newer, db))

    def test_without_threshold_older_than_newest(self):
        db = SOURCES
        self.assertIsNone(N.min_recommended("latewarp", db))
        w = N.outdated_warning("latewarp", "310.6.0.0", "refrakt's store", {"version": "310.7.0.0", "game": "G"}, db)
        self.assertIn("older than the newest copy found (G has 310.7.0.0)", w)
        self.assertIsNone(N.outdated_warning("latewarp", "310.7.0.0", "x", {"version": "310.7.0.0", "game": "G"}, db))
        self.assertIsNone(N.outdated_warning("latewarp", "310.7.0.0", "x", None, db))

    def test_scan_and_status_report_warn(self):
        make_pe(self.lib1 / "steamapps/common/OldGame/nvngx_dlssnr.dll", (310, 8, 0, 0))
        rep = N.scan_report(N.scan_locations(N.all_locations()), SOURCES)
        self.assertEqual(rep["components"]["dlssnr"]["newest"]["game"], "Old Game")
        self.assertTrue(any("outdated" in w and "update the game" in w for w in rep["warnings"]))
        with contextlib.redirect_stdout(io.StringIO()):
            R.main(["nvidia-files", "get", "dlssnr"])
        st = N.status_report(SOURCES)
        self.assertIn("outdated", st["components"]["dlssnr"]["warning"])
        self.assertTrue(st["components"]["latewarp"].get("needs"))
        self.assertIn("AC Shooter", st["components"]["latewarp"]["needs"])  # only an anti-cheat source known
        self.assertIn("never launches it", st["components"]["latewarp"]["needs"])

    def test_status_json_cli(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(R.main(["nvidia-files", "status", "--json"]), 0)
        d = json.loads(out.getvalue())
        self.assertEqual(set(d["components"]), set(N.ALL_COMPONENTS))
        self.assertTrue(d["hints"])
        self.assertTrue(d["nvidia"])

    def test_status_no_nvidia(self):
        os.environ["REFRAKT_GPU_VENDOR"] = "amd"
        try:
            d = N.status_report()
        finally:
            os.environ["REFRAKT_GPU_VENDOR"] = "nvidia"
        self.assertFalse(d["nvidia"])
        self.assertEqual(len(d["hints"]), 1)
        self.assertIn("only used on an NVIDIA GPU", d["hints"][0])

    def test_shipped_sources_file(self):
        db = N.load_sources(_DIR.parent / "data/nvidia_sources.json")
        for comp in db["components"]:
            self.assertIsNotNone(N.resolve_component(comp))
        self.assertEqual(N.min_recommended("dlssnr", db)["version"], "310.9.16.0")
        for g in N.examples("dlssnr", db):
            self.assertIsNone(g["anti_cheat"])


if __name__ == "__main__":
    unittest.main()

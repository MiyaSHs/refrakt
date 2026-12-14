# SPDX-License-Identifier: MIT-0
"""Tests for cli/refrakt_games.py (games list/add/set, play, dlss5 status).
Everything runs against fake fixture trees under a temporary HOME; nothing is
launched (play uses --dry-run, gamescope and refrakt-blockcheck are fakes)."""
import contextlib
import importlib.util
import io
import json
import os
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path

_DIR = Path(__file__).resolve().parent.parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, _DIR / file)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# Nothing in this module may touch the real home (e.g. the games-api.json
# cache): a temporary HOME / XDG_CACHE_HOME for the whole run, before import.
_MODULE_TMP = tempfile.TemporaryDirectory()
os.environ.update(HOME=_MODULE_TMP.name, XDG_CACHE_HOME=os.path.join(_MODULE_TMP.name, ".cache"))

R = _load("refrakt_cli_games", "refrakt.py")
G = R._games_module()

STEAM_ID = G.STEAM_ID_BASE + 4242

GAME_KEYS = {"id", "name", "source", "command", "launch_kind", "steam_appid", "install_dir",
             "exe", "api", "runtime", "art", "hero", "header", "logo", "icon", "inject",
             "inject_supported", "mode", "mode_default", "mode_forced", "preset", "remembered",
             "launch_options", "launch_options_current", "steam_ready", "play_command"}


def manifest(appid, name, installdir, flags=4):
    return (f'"AppState"\n{{\n\t"appid"\t\t"{appid}"\n\t"name"\t\t"{name}"\n'
            f'\t"StateFlags"\t\t"{flags}"\n\t"installdir"\t\t"{installdir}"\n'
            f'\t"LastOwner"\t\t"{STEAM_ID}"\n}}\n')


def write(p: Path, data, mode=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        p.write_bytes(data)
    else:
        p.write_text(data)
    if mode:
        os.chmod(p, mode)
    return p


def fake_pe(marker=b"d3d12.dll"):
    return b"MZ" + b"\0" * 200 + b"KERNEL32.dll\0" + marker + b"\0" + b"\0" * 4000


def fake_elf(marker=b"libvulkan.so.1"):
    return b"\x7fELF" + b"\0" * 5000 + marker + b"\0"


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self._env = dict(os.environ)
        for k in ("REFRAKT_CONFIG", "REFRAKT_STEAM_ROOT", "SteamAppId", "SteamGameId",
                  "REFRAKT_DLSS5_SHM", "DLSSNR_SHM", "DLSSNR_UID", "REFRAKT_PRESETS_DIR"):
            os.environ.pop(k, None)
        os.environ.update(HOME=str(self.home), XDG_CONFIG_HOME=str(self.home / ".config"),
                          XDG_DATA_HOME=str(self.home / ".local/share"),
                          XDG_CACHE_HOME=str(self.home / ".cache"),
                          XDG_RUNTIME_DIR=str(self.home / "run"))
        self._saved = (G.SYSTEM_APP_DIRS, G.SYSTEM_FLATPAK_EXPORTS, R.find_blockcheck,
                       R.detect_monitor)
        G.SYSTEM_APP_DIRS = []
        G.SYSTEM_FLATPAK_EXPORTS = []
        R.detect_monitor = lambda: (1920, 1080, 60.0)
        G._API_CACHE = None
        # fake blockcheck: blocks SteamAppId 300 and commands mentioning "Blocked"
        bc = write(self.home / "bin/refrakt-blockcheck",
                   "#!/bin/sh\n"
                   'if [ "$SteamAppId" = 300 ]; then echo "refrakt-blockcheck v1 BLOCKED anti-cheat (test)"; exit 10; fi\n'
                   'case "$*" in *Blocked*) echo "refrakt-blockcheck v1 BLOCKED test list"; exit 10;; esac\n'
                   'echo "refrakt-blockcheck v1 ALLOWED"\n', 0o755)
        R.find_blockcheck = lambda: bc
        self.build_steam()

    def tearDown(self):
        (G.SYSTEM_APP_DIRS, G.SYSTEM_FLATPAK_EXPORTS, R.find_blockcheck,
         R.detect_monitor) = self._saved
        os.environ.clear()
        os.environ.update(self._env)
        self.tmp.cleanup()

    def build_steam(self):
        root = self.home / ".local/share/Steam"
        lib2 = self.home / "games/SteamLibrary"
        sa, sa2 = root / "steamapps", lib2 / "steamapps"
        write(sa / "libraryfolders.vdf",
              '"libraryfolders"\n{\n\t"0"\n\t{\n\t\t"path"\t\t"%s"\n\t}\n'
              '\t"1"\n\t{\n\t\t"path"\t\t"%s" // second library\n\t}\n}\n' % (root, lib2))
        # 100: Proton game (compatdata), UE layout, DX12
        write(sa / "appmanifest_100.acf", manifest(100, "Alpha Game", "Alpha"))
        (sa / "compatdata/100").mkdir(parents=True)
        write(sa / "common/Alpha/Alpha.exe", b"MZ" + b"\0" * 100)  # stub
        write(sa / "common/Alpha/unins000.exe", fake_pe(b"d3d9.dll") * 50)
        write(sa / "common/Alpha/Alpha/Binaries/Win64/Alpha-Win64-Shipping.exe", fake_pe())
        # 200: native Vulkan ELF in the second library
        write(sa2 / "appmanifest_200.acf", manifest(200, "beta native", "Beta"))
        write(sa2 / "common/Beta/beta.x86_64", fake_elf(), 0o755)
        # 300: ships EasyAntiCheat (and is on the fake blocklist)
        write(sa / "appmanifest_300.acf", manifest(300, "Gamma Online", "Gamma"))
        (sa / "compatdata/300").mkdir(parents=True)
        write(sa / "common/Gamma/Gamma.exe", fake_pe(b"D3D11.dll"))
        (sa / "common/Gamma/EasyAntiCheat").mkdir(parents=True)
        # tools: skipped
        write(sa / "appmanifest_1493710.acf", manifest(1493710, "Proton Experimental", "Proton - Experimental"))
        write(sa / "appmanifest_228980.acf", manifest(228980, "Steamworks Shared", "Steamworks Shared"))
        # art: new layout for 100, old layout for 200
        lc = root / "appcache/librarycache"
        write(lc / "100/aaaa/library_600x900.jpg", b"x")
        write(lc / "100/bbbb/library_hero.jpg", b"x")
        write(lc / "100/bbbb/library_hero_blur.jpg", b"x")
        write(lc / "100/cccc/library_header.jpg", b"x")
        write(lc / "100/dddd/logo.png", b"x")
        write(lc / ("100/" + "e" * 40 + ".jpg"), b"x")
        write(lc / "200_library_600x900.jpg", b"x")
        write(lc / "200_header.jpg", b"x")
        write(lc / "200_icon.jpg", b"x")
        # launch options for 100 (account = LastOwner - base)
        write(root / "userdata/4242/config/localconfig.vdf",
              '"UserLocalConfigStore"\n{\n "Software"\n {\n  "Valve"\n  {\n   "Steam"\n   {\n'
              '    "apps"\n    {\n     "100"\n     {\n      "LaunchOptions"  "refrakt play -- %command%"\n'
              '     }\n     "300"\n     {\n      "LastPlayed" "1"\n     }\n    }\n   }\n  }\n }\n}\n')

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = R.main(list(argv))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def games(self, *extra):
        code, out, err = self.cli("games", "list", "--json", *extra)
        self.assertEqual(code, 0, err)
        return {g["id"]: g for g in json.loads(out)["games"]}


class Vdf(unittest.TestCase):
    def test_parse(self):
        d = G.vdf_parse('"a"\n{\n "b" "x \\"q\\" y" // c\n "C" { "d" "e" }\n "url" "steam://x//y"\n}\n')
        self.assertEqual(d["a"]["b"], 'x "q" y')
        self.assertEqual(G.vdf_get(d, "A", "c", "D"), "e")
        self.assertEqual(d["a"]["url"], "steam://x//y")

    def test_sanitize_and_prettify(self):
        self.assertEqual(G.sanitize_id("Foo Bar!.EXE"), "foo_bar_.exe")
        self.assertEqual(G.prettify("my_cool-game"), "My Cool Game")


class Scan(Base):
    def test_steam_list(self):
        gs = self.games("--no-check")
        self.assertEqual(set(gs), {"steam_100", "steam_200", "steam_300"})
        for g in gs.values():
            self.assertTrue(GAME_KEYS <= set(g), GAME_KEYS - set(g))
        a = gs["steam_100"]
        self.assertTrue(a["exe"].endswith("Alpha-Win64-Shipping.exe"))
        self.assertEqual((a["api"], a["runtime"]), ("dx12", "proton"))
        self.assertEqual(a["command"], ["steam", "steam://rungameid/100"])
        self.assertEqual(a["play_command"], ["xdg-open", "steam://rungameid/100"])
        self.assertTrue(a["art"].endswith("library_600x900.jpg"))
        self.assertTrue(a["hero"].endswith("library_hero.jpg"))
        self.assertTrue(a["header"].endswith("library_header.jpg"))
        self.assertTrue(a["logo"].endswith("logo.png"))
        self.assertTrue(a["icon"].endswith("e" * 40 + ".jpg"))
        self.assertTrue(a["steam_ready"])
        self.assertEqual(a["launch_options"], "refrakt play -- %command%")
        self.assertEqual((a["mode"], a["mode_default"]), ("inject", "inject"))
        b = gs["steam_200"]
        self.assertEqual((b["api"], b["runtime"]), ("vulkan", "native"))
        self.assertTrue(b["art"].endswith("200_library_600x900.jpg"))
        self.assertTrue(b["icon"].endswith("200_icon.jpg"))
        self.assertFalse(b["steam_ready"])
        self.assertIsNone(b["launch_options_current"])
        c = gs["steam_300"]
        self.assertEqual(c["api"], "dx11")
        self.assertFalse(c["inject"]["allowed"])
        self.assertEqual(c["inject"]["anticheat"], ["EasyAntiCheat"])
        self.assertIn("EasyAntiCheat", c["inject"]["reason"])
        self.assertEqual(c["mode"], "overlay")
        self.assertEqual(c["launch_options_current"], "")
        # sorted by name, case-insensitive
        code, out, _ = self.cli("games", "list", "--json", "--no-check")
        self.assertEqual([g["name"] for g in json.loads(out)["games"]],
                         ["Alpha Game", "beta native", "Gamma Online"])

    def test_blockcheck_gets_steam_appid(self):
        shutil_rm = self.home / ".local/share/Steam/steamapps/common/Gamma/EasyAntiCheat"
        shutil_rm.rmdir()
        gs = self.games()
        self.assertTrue(gs["steam_100"]["inject"]["allowed"])
        self.assertFalse(gs["steam_300"]["inject"]["allowed"])
        self.assertIn("anti-cheat (test)", gs["steam_300"]["inject"]["reason"])

    def test_flatpak_sober_and_desktop(self):
        exp = self.home / ".local/share/flatpak/exports/share"
        write(exp / "applications/org.vinegarhq.Sober.desktop",
              "[Desktop Entry]\nName=Sober\nExec=/usr/bin/flatpak run org.vinegarhq.Sober\n"
              "Icon=org.vinegarhq.Sober\nX-Flatpak=org.vinegarhq.Sober\nCategories=Network;\n")
        write(exp / "icons/hicolor/64x64/apps/org.vinegarhq.Sober.png", b"x")
        write(exp / "icons/hicolor/256x256/apps/org.vinegarhq.Sober.png", b"x")
        apps = self.home / ".local/share/applications"
        write(apps / "alpha.desktop", "[Desktop Entry]\nName=Alpha\nExec=steam steam://rungameid/100\n"
              "Categories=Game;\n")
        write(apps / "steam.desktop", "[Desktop Entry]\nName=Steam\nExec=steam %U\nCategories=Game;\n")
        write(apps / "hidden.desktop", "[Desktop Entry]\nName=H\nExec=hgame\nNoDisplay=true\nCategories=Game;\n")
        tux = write(self.home / "opt/tux/tuxgame", fake_elf(b"libGL.so.1"), 0o755)
        write(apps / "tux.desktop", f"[Desktop Entry]\nName=Tux Game\nExec={tux} %f\nCategories=Game;ArcadeGame;\n")
        gs = self.games()
        sober = gs["org.vinegarhq.sober"]
        self.assertEqual(sober["command"], ["flatpak", "run", "org.vinegarhq.Sober"])
        self.assertFalse(sober["inject"]["allowed"])
        self.assertIn("Sober", sober["inject"]["reason"])
        self.assertEqual(sober["mode"], "overlay")
        self.assertTrue(sober["icon"].endswith("256x256/apps/org.vinegarhq.Sober.png"))
        self.assertEqual(sober["play_command"][1:], ["play", "--", "flatpak", "run", "org.vinegarhq.Sober"])
        t = gs["tuxgame"]
        self.assertEqual((t["source"], t["api"], t["runtime"]), ("desktop", "opengl", "native"))
        self.assertFalse(t["inject_supported"])
        self.assertEqual(t["mode"], "overlay")
        self.assertEqual(t["command"], [str(tux)])
        self.assertNotIn("steam", gs)
        self.assertNotIn("hgame", gs)
        self.assertEqual(len([g for g in gs.values() if g["name"] == "Alpha"]), 0)


def appinfo_v29(apps: dict[int, str]) -> bytes:
    """Minimal binary appcache/appinfo.vdf (v29, string table) with
    appinfo/common/type for each app."""
    strings = ["appinfo", "common", "type", "name"]
    idx = {k: i for i, k in enumerate(strings)}
    body = b""
    for appid, typ in apps.items():
        kv = (b"\x00" + struct.pack("<I", idx["appinfo"]) + b"\x00" + struct.pack("<I", idx["common"])
              + b"\x01" + struct.pack("<I", idx["name"]) + b"X\0"
              + b"\x01" + struct.pack("<I", idx["type"]) + typ.encode() + b"\0"
              + b"\x08\x08\x08")
        rec = struct.pack("<IIQ", 2, 0, 0) + b"\0" * 20 + struct.pack("<I", 1) + b"\0" * 20 + kv
        body += struct.pack("<II", appid, len(rec)) + rec
    body += struct.pack("<I", 0)
    st_off = 16 + len(body)
    table = struct.pack("<I", len(strings)) + b"".join(x.encode() + b"\0" for x in strings)
    return struct.pack("<IIQ", 0x07564429, 1, st_off) + body + table


class Safety(Base):
    """Anti-cheat anywhere in the tree, Steam app types, Source engine API."""

    def test_anticheat_deep_and_kinds(self):
        sa = self.home / ".local/share/Steam/steamapps"
        # ACE deep inside the tree (UE layout), not in the top 3 levels
        write(sa / "appmanifest_400.acf", manifest(400, "Delta Online", "Delta"))
        (sa / "compatdata/400").mkdir(parents=True)
        write(sa / "common/Delta/Client/Binaries/Win64/Client-Win64-Shipping.exe", fake_pe(b"d3d11.dll"))
        write(sa / "common/Delta/Client/Binaries/Win64/ThirdParty/AntiCheatExpert/x/y/SGuard64.exe", b"MZ")
        # mhyprot driver file
        write(sa / "appmanifest_500.acf", manifest(500, "Epsilon Impact", "Eps"))
        write(sa / "common/Eps/Eps.exe", fake_pe(b"d3d11.dll"))
        write(sa / "common/Eps/data/drivers/mhyprot3.sys", b"x")
        gs = self.games("--no-check")
        self.assertEqual(gs["steam_400"]["inject"]["anticheat"], ["Tencent ACE"])
        self.assertEqual(gs["steam_400"]["mode"], "overlay")
        self.assertFalse(gs["steam_400"]["inject"]["allowed"])
        self.assertEqual(gs["steam_500"]["inject"]["anticheat"], ["HoYoverse mhyprot"])
        for n, lab in (("vgk.sys", "Riot Vanguard"), ("x3.xem", "XIGNCODE3"), ("GameGuard", "nProtect GameGuard"),
                       ("FACEITClient.exe", "FACEIT"), ("BEService_x64.exe", "BattlEye"),
                       ("start_protected_game.exe", "EasyAntiCheat"), ("ACE-Base64.sys", "Tencent ACE")):
            self.assertEqual(G._anticheat_label(n), lab, n)
        for n in ("Engine", "Paks", "facebook.dll", "gamemode.ini", "readme.txt"):
            self.assertIsNone(G._anticheat_label(n), n)

    def test_incomplete_anticheat_scan_defaults_to_overlay(self):
        old = G.ANTICHEAT_CAP
        G.ANTICHEAT_CAP = 2
        try:
            labels, complete = G.scan_anticheat(self.home / ".local/share/Steam/steamapps/common/Alpha", cap=2)
            self.assertFalse(complete)
            orig = G.scan_anticheat
            G.scan_anticheat = lambda root, cap=2: orig(root, cap=2)
            try:
                a = self.games("--no-check")["steam_100"]
            finally:
                G.scan_anticheat = orig
        finally:
            G.ANTICHEAT_CAP = old
        self.assertEqual(a["mode_default"], "overlay")
        self.assertIn("anti-cheat", a["inject_note"])

    def test_steam_tools_filtered_by_appinfo(self):
        sa = self.home / ".local/share/Steam/steamapps"
        write(sa / "appmanifest_600.acf", manifest(600, "Paint Studio", "Paint"))
        write(sa / "common/Paint/paint.exe", fake_pe(b"d3d11.dll"))
        write(sa / "appmanifest_431960.acf", manifest(431960, "Wallpaper Engine", "wallpaper_engine"))
        write(sa / "common/wallpaper_engine/wallpaper64.exe", fake_pe(b"d3d11.dll"))
        root = self.home / ".local/share/Steam"
        gs = self.games("--no-check")
        self.assertNotIn("steam_431960", gs)      # fallback list without appinfo
        self.assertIn("steam_600", gs)
        write(root / "appcache/appinfo.vdf", appinfo_v29({100: "Game", 600: "Application", 200: "Tool",
                                                          300: "Beta"}))
        self.assertEqual(G.steam_app_types(root, {100, 600, 200, 999}),
                         {100: "game", 600: "application", 200: "tool"})
        gs = self.games("--no-check")
        self.assertNotIn("steam_600", gs)
        self.assertNotIn("steam_200", gs)
        self.assertIn("steam_100", gs)
        self.assertIn("steam_300", gs)  # "beta" = playtest: still a game

    def test_source_engine_api(self):
        sa = self.home / ".local/share/Steam/steamapps"
        # Source 1 under Proton: engine.dll -> D3D9 via DXVK (injectable)
        write(sa / "appmanifest_700.acf", manifest(700, "Source Proton", "SrcP"))
        (sa / "compatdata/700").mkdir(parents=True)
        write(sa / "common/SrcP/hl2.exe", b"MZ" + b"\0" * 300)
        write(sa / "common/SrcP/bin/engine.dll", b"MZ")
        # Source 1 native with DXVK-native -> Vulkan
        write(sa / "appmanifest_800.acf", manifest(800, "Source Native", "SrcN"))
        write(sa / "common/SrcN/hl2_linux", fake_elf(b"libSDL2"), 0o755)
        write(sa / "common/SrcN/bin/engine.so", b"x")
        write(sa / "common/SrcN/bin/libdxvk_d3d9.so", b"x")
        write(sa / "common/SrcN/bin/libtogl.so", b"x")
        # Source 2 under Proton -> D3D11
        write(sa / "appmanifest_900.acf", manifest(900, "Source Two", "Src2"))
        (sa / "compatdata/900").mkdir(parents=True)
        write(sa / "common/Src2/game/bin/win64/project.exe", b"MZ" + b"\0" * 300)
        write(sa / "common/Src2/game/bin/win64/engine2.dll", b"MZ")
        write(sa / "common/Src2/game/bin/win64/rendersystemdx11.dll", b"MZ")
        gs = self.games("--no-check")
        self.assertEqual((gs["steam_700"]["api"], gs["steam_700"]["runtime"]), ("dx9", "proton"))
        self.assertEqual(gs["steam_700"]["mode_default"], "inject")
        self.assertEqual(gs["steam_800"]["api"], "vulkan")
        self.assertEqual(gs["steam_900"]["api"], "dx11")
        self.assertEqual(G.source_engine_api(str(self.home / "nope"), "proton"), None)

    def test_api_cache_stays_in_temp_home(self):
        self.games("--no-check")
        self.assertTrue((self.home / ".cache/refrakt/games-api.json").is_file())
        self.assertTrue(str(G._api_cache_file()).startswith(str(self.home)))


class GamesIni(Base):
    def test_add_set_remove_round_trip(self):
        folder = self.home / "Games/my_cool-game"
        write(folder / "MyCoolGame.exe", fake_pe(b"d3d11.dll") * 3)
        write(folder / "UnityCrashHandler64.exe", fake_pe() * 9)
        write(folder / "tools/editor.exe", fake_pe() * 9)
        code, out, err = self.cli("games", "add", str(folder), "--json")
        self.assertEqual(code, 0, err)
        g = json.loads(out)
        self.assertEqual(g["id"], "mycoolgame")
        self.assertEqual(g["name"], "My Cool Game")
        self.assertEqual((g["source"], g["api"], g["runtime"]), ("custom", "dx11", "wine"))
        self.assertTrue(g["exe"].endswith("MyCoolGame.exe"))
        self.assertIn(g["command"][0], ("wine", "umu-run"))
        self.assertEqual(g["candidates"][0], g["exe"])
        ini = (self.home / ".config/refrakt/games.ini").read_text()
        # REUSE-IgnoreStart
        self.assertTrue(ini.startswith("# SPDX-License-Identifier: MIT-0"))
        # REUSE-IgnoreEnd
        self.assertIn("[game.mycoolgame]", ini)
        self.assertIn("mycoolgame", self.games("--no-check"))

        write(self.home / ".config/refrakt/presets/Crisp.ini", "[general]\nchain = sharpen\n")
        code, out, err = self.cli("games", "set", "mycoolgame", "--mode", "overlay", "--preset", "Crisp", "--json")
        self.assertEqual(code, 0, err)
        g = json.loads(out)
        self.assertEqual((g["mode"], g["preset"], g["remembered"]), ("overlay", "Crisp", True))
        code, out, err = self.cli("games", "set", "mycoolgame", "--preset", "", "--json")
        self.assertEqual(json.loads(out)["preset"], "")
        code, _, err = self.cli("games", "set", "mycoolgame", "--preset", "Nope")
        self.assertEqual(code, 2)
        code, out, _ = self.cli("games", "remove", "mycoolgame")
        self.assertEqual(code, 0)
        self.assertNotIn("mycoolgame", self.games("--no-check"))

    def test_add_errors(self):
        (self.home / "empty").mkdir()
        code, _, err = self.cli("games", "add", str(self.home / "empty"))
        self.assertEqual(code, 2)
        self.assertIn("No game executable found in this folder", err)
        code, _, err = self.cli("games", "add", str(self.home / "missing"))
        self.assertEqual(code, 2)

    def test_add_native_elf(self):
        exe = write(self.home / "Games/Tux/tux.x86_64", fake_elf(), 0o755)
        code, out, err = self.cli("games", "add", str(exe), "--name", "Tux", "--json")
        g = json.loads(out)
        self.assertEqual((g["id"], g["command"], g["api"], g["runtime"]), ("tux.x86_64", [str(exe)], "vulkan", "native"))
        self.assertEqual(g["mode"], "inject")

    def test_set_inject_refused_when_blocked(self):
        code, _, err = self.cli("games", "set", "steam_300", "--mode", "inject")
        self.assertEqual(code, 3)
        self.assertIn("EasyAntiCheat", err)
        self.assertFalse((self.home / ".config/refrakt/games.ini").exists())

    def test_remembered_inject_forced_to_overlay(self):
        write(self.home / ".config/refrakt/games.ini", "[game.steam_300]\nmode = inject\n"
              "[game.steam_100]\nmode = overlay\n")
        gs = self.games()
        self.assertEqual((gs["steam_300"]["mode"], gs["steam_300"]["mode_forced"]), ("overlay", True))
        self.assertEqual((gs["steam_100"]["mode"], gs["steam_100"]["mode_default"],
                          gs["steam_100"]["remembered"]), ("overlay", "inject", True))
        code, out, _ = self.cli("games", "show", "steam_100", "--json")
        self.assertEqual(json.loads(out)["id"], "steam_100")
        code, _, _ = self.cli("games", "show", "nope")
        self.assertEqual(code, 2)

    def test_launch(self):
        code, out, _ = self.cli("games", "launch", "steam_200", "--dry-run")
        self.assertEqual(code, 4)
        self.assertIn("refrakt play -- %command%", out)
        code, out, _ = self.cli("games", "launch", "steam_100", "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn("xdg-open steam://rungameid/100", out)


class Play(Base):
    def setUp(self):
        super().setUp()
        self.gs = write(self.home / "bin/gamescope", "#!/bin/sh\nexit 0\n", 0o755)
        os.environ["REFRAKT_GAMESCOPE"] = str(self.gs)

    def test_overlay_default(self):
        code, out, err = self.cli("play", "--dry-run", "--", "wine", "/g/Foo.exe")
        self.assertEqual(code, 0, err)
        self.assertIn("mode=overlay", out)
        self.assertIn(str(self.gs), out)
        self.assertIn("REFRAKT_PROFILE=foo", out)

    def test_inject_from_games_ini_with_preset(self):
        write(self.home / ".config/refrakt/presets/Crisp.ini", "[general]\nchain = sharpen\n")
        write(self.home / ".config/refrakt/games.ini", "[game.foo]\nmode = inject\npreset = Crisp\n")
        code, out, err = self.cli("play", "--dry-run", "--", "wine", "/g/Foo.exe")
        self.assertEqual(code, 0, err)
        self.assertIn("mode=inject preset=Crisp", out)
        self.assertIn("REFRAKT_MODE=injector", out)
        self.assertIn("would apply preset", out)
        self.assertNotIn(str(self.gs), out)

    def test_inject_blocked_falls_back(self):
        code, out, err = self.cli("play", "--mode", "inject", "--dry-run", "--", "wine", "/g/Blocked.exe")
        self.assertEqual(code, 0, err)
        self.assertIn("Overlay mode instead", err)
        self.assertIn("mode=overlay", out)
        self.assertIn(str(self.gs), out)

    def test_upscale_from_games_ini(self):
        write(self.home / ".config/refrakt/games.ini", "[game.foo]\nupscaler = sgsr\nrender_scale = 2\n")
        # a gamescope without SGSR (older build): falls back to auto
        code, out, err = self.cli("play", "--dry-run", "--", "wine", "/g/Foo.exe")
        self.assertIn(" -w 960 -h 540 -F fsr ", out)
        write(self.gs, "#!/bin/sh\n# sgsr\nexit 0\n", 0o755)
        code, out, err = self.cli("play", "--dry-run", "--", "wine", "/g/Foo.exe")
        self.assertEqual(code, 0, err)
        self.assertIn(" -F sgsr ", out)
        self.assertIn("upscaling: game renders at", err)
        code, out, err = self.cli("games", "set", "foo", "--upscaler", "", "--render-scale", "1.5")
        self.assertEqual(code, 0, err)
        ini = (self.home / ".config/refrakt/games.ini").read_text()
        self.assertNotIn("upscaler", ini)
        self.assertIn("render_scale = 1.5", ini)
        code, _, err = self.cli("games", "set", "foo", "--render-scale", "0.5")
        self.assertEqual(code, 2)

    def test_steam_env_id(self):
        os.environ["SteamAppId"] = "300"
        write(self.home / ".config/refrakt/games.ini", "[game.steam_300]\nmode = inject\n")
        code, out, err = self.cli("play", "--dry-run", "--", "/x/reaper", "SteamLaunch", "AppId=300",
                                  "--", "/x/proton", "waitforexitandrun", "/g/Gamma.exe")
        self.assertEqual(code, 0, err)
        self.assertIn("id=steam_300 mode=overlay", out)

    def test_session_json(self):
        write(self.home / ".config/refrakt/games.ini", "[game.foo]\nname = Foo Game\n")
        R.write_session(["wine", "/g/Foo.exe"], mode="overlay", preset="Crisp")
        s = json.loads((self.home / "run/refrakt/session.json").read_text())
        self.assertEqual((s["id"], s["name"], s["mode"], s["preset"], s["pid"]),
                         ("foo", "Foo Game", "overlay", "Crisp", os.getpid()))
        R.write_session(["steam", "steam://rungameid/100"], mode="inject", preset=None)
        s = json.loads((self.home / "run/refrakt/session.json").read_text())
        self.assertEqual((s["id"], s["name"], s["preset"]), ("steam_100", "Alpha Game", ""))

    def test_gl_backend_zink_from_games_ini(self):
        gl = write(self.home / "g/glgame", "", 0o755)
        gl.write_bytes(fake_elf(b"libGL.so.1"))
        saved = R.zink_check
        R.zink_check = lambda *a, **k: (True, "zink Vulkan 1.4(test)")
        try:
            write(self.home / ".config/refrakt/games.ini", "[game.glgame]\nmode = inject\ngl_backend = zink\n")
            code, out, err = self.cli("play", "--dry-run", "--", str(gl))
            self.assertEqual(code, 0, err)
            self.assertIn("MESA_LOADER_DRIVER_OVERRIDE=zink", out)
            self.assertIn("Mesa Zink", err)
            code, out, err = self.cli("play", "--dry-run", "--gl-backend", "native", "--", str(gl))
            self.assertNotIn("MESA_LOADER_DRIVER_OVERRIDE", out)
            # auto, not verified: native, with a hint
            write(self.home / ".config/refrakt/games.ini", "[game.glgame]\nmode = inject\n")
            code, out, err = self.cli("play", "--dry-run", "--", str(gl))
            self.assertNotIn("MESA_LOADER_DRIVER_OVERRIDE", out)
            self.assertIn("gl-backend zink", err)
        finally:
            R.zink_check = saved

    def test_games_set_gl_backend(self):
        code, out, err = self.cli("games", "set", "steam_100", "--gl-backend", "zink")
        self.assertEqual(code, 0, err)
        self.assertIn("gl_backend = zink", (self.home / ".config/refrakt/games.ini").read_text())
        code, out, err = self.cli("games", "set", "steam_100", "--gl-backend", "auto")
        self.assertEqual(code, 0, err)
        self.assertNotIn("gl_backend = ", (self.home / ".config/refrakt/games.ini").read_text())


class Dlss5(Base):
    def header(self, state=4, version=19, hb=1, reason=b"ok"):
        h = bytearray(4096)
        struct.pack_into("<II", h, 0, 0x32524E47, version)
        struct.pack_into("<I", h, 32, hb)
        struct.pack_into("<I", h, 176, state)
        h[260:260 + len(reason)] = reason
        return bytes(h)

    def test_status(self):
        shm = self.home / "shm.bin"
        os.environ["REFRAKT_DLSS5_SHM"] = str(shm)
        os.environ["REFRAKT_DLSS5_AGENT_DIR"] = str(self.home / "agent")  # no refraktd agent
        os.environ["PATH"] = str(self.home / "nobin")
        st = G.dlss5_status(sleep=lambda s: None)
        self.assertEqual((st["installed"], st["channel_present"], st["state"]), (False, False, "absent"))
        self.assertIn("not installed", st["message"])
        self.assertFalse(shm.exists())  # read-only

        write(self.home / ".local/bin/dlssnr-helper", "#!/bin/sh\n", 0o755)
        shm.write_bytes(self.header())
        st = G.dlss5_status(sleep=lambda s: shm.write_bytes(self.header(hb=2)))
        self.assertEqual((st["installed"], st["state"], st["alive"], st["reason"]),
                         (True, "running", True, "ok"))
        self.assertEqual(st["message"], "DLSS5 helper is running")

        st = G.dlss5_status(sleep=lambda s: None)  # heartbeat frozen: stale
        self.assertFalse(st["alive"])
        self.assertIn("dlssnr-helper start", st["message"])

        # refraktd's auto-start agent (agent.status)
        agent = self.home / "agent"
        agent.mkdir()
        status = agent / "agent.status"
        status.write_text(f"state=starting\nmessage=starting helper\nowned=0\nauto_start=1\ntime={time.time():.0f}\n")
        st = G.dlss5_status(sleep=lambda s: None)
        self.assertEqual(st["auto"]["state"], "starting")
        self.assertIn("starting", st["message"])
        status.write_text(f"state=failed\nmessage=error: proton missing\nowned=0\nauto_start=1\ntime={time.time():.0f}\n")
        self.assertEqual(G.dlss5_status(sleep=lambda s: None)["message"], "DLSS5 helper failed: error: proton missing")
        status.write_text(f"state=idle\nmessage=\nowned=0\nauto_start=1\ntime={time.time():.0f}\n")
        self.assertIn("automatically", G.dlss5_status(sleep=lambda s: None)["message"])
        status.write_text(f"state=running\nmessage=helper running\nowned=42\nauto_start=1\ntime={time.time():.0f}\n")
        self.assertEqual(G.dlss5_auto_line(G.dlss5_status(sleep=lambda s: None)["auto"]),
                         "running: helper running (started by refraktd)")
        self.assertIn("refraktd not running", G.dlss5_auto_line({"alive": False}))
        self.assertIn("auto_start = false", G.dlss5_auto_line({"alive": True, "auto_start": False}))
        status.write_text(f"state=failed\nmessage=x\nowned=0\nauto_start=1\ntime={time.time() - 60:.0f}\n")
        st = G.dlss5_status(sleep=lambda s: None)  # refraktd gone: stale status ignored
        self.assertFalse(st["auto"]["alive"])
        self.assertIn("dlssnr-helper start", st["message"])

        shm.write_bytes(self.header(version=18))
        self.assertEqual(G.dlss5_status(sleep=lambda s: None)["state"], "bad_version")
        code, out, _ = self.cli("dlss5", "status", "--json")
        self.assertEqual(json.loads(out)["channel"], str(shm))


class Blocked(unittest.TestCase):
    def test_inject_blocked_env(self):
        seen = {}

        def runner(argv, **kw):
            seen.update(kw)

            class Res:
                returncode = 0
                stdout = "refrakt-blockcheck v1 ALLOWED\n"
            return Res()

        self.assertIsNone(R.inject_blocked(["game"], exe="/x", runner=runner, env={"SteamAppId": "5"}))
        self.assertEqual(seen["env"]["SteamAppId"], "5")
        self.assertIsNotNone(R.inject_blocked(["flatpak", "run", "org.vinegarhq.Sober"], exe="/x",
                                              runner=runner))


HINTS_DB = {
    "feature_titles": {"ssr": "SSR", "ao": "AO", "gi": "GI", "aa": "TAA", "bloom": "bloom"},
    "feature_effects": {"ssr": ["refrakt_ssr"], "ao": ["ssao", "refrakt_ssgi"], "gi": ["refrakt_ssgi"],
                        "aa": ["taa"], "bloom": ["bloom"]},
    "mild_features": ["bloom"],
    "engines": {"eng": {"name": "Eng", "exe": ["eng_launcher"],
                        "features": {"ssr": {"has": True, "off": "Menu > SSR"}, "ao": False,
                                     "aa": {"has": True, "off": False}, "bloom": {"has": True, "off": False}}}},
    "games": {
        "100": {"name": "Shiny", "engine": "eng", "exe": ["shiny"],
                "features": {"ao": {"has": True, "off": "Video > AO"}, "gi": {"has": True, "off": "Video > RT"}}},
        "200": {"name": "Flat", "engine": "eng", "unverified": True, "features": {"ssr": False},
                "recommend": {"taa": {"rec": "on", "reason": "override"}}},
        "201": {"name": "Flat DLC", "same_as": "200"},
    },
}


class Hints(unittest.TestCase):
    def look(self, **kw):
        return G.lookup_hints(db=HINTS_DB, **kw)

    def test_appid_merges_engine_defaults(self):
        h = self.look(appid=100)
        self.assertEqual((h["matched"], h["engine"]), ("appid", "eng"))
        self.assertEqual(h["features"]["ssr"]["source"], "engine")
        self.assertEqual(h["features"]["ao"]["source"], "game")  # game wins over the engine's "no AO"
        e = h["effects"]
        self.assertEqual(e["refrakt_ssr"]["rec"], "off_unless")
        self.assertIn("Menu > SSR", e["refrakt_ssr"]["unless"])
        self.assertEqual(e["taa"]["rec"], "off")  # can't be turned off
        self.assertEqual(e["bloom"]["rec"], "on")  # mild feature: never off
        # AO + GI both apply to refrakt_ssgi: both in-game switches are named
        self.assertEqual(e["refrakt_ssgi"]["rec"], "off_unless")
        self.assertIn("Video > AO", e["refrakt_ssgi"]["unless"])
        self.assertIn("Video > RT", e["refrakt_ssgi"]["unless"])
        self.assertFalse(e["ssao"]["unverified"])

    def test_exe_fallback_overrides_and_same_as(self):
        self.assertEqual(self.look(exe="C:\\Games\\Shiny.exe")["key"], "100")
        h = self.look(appid=201)
        self.assertEqual(h["key"], "201")
        self.assertEqual(h["effects"]["refrakt_ssr"]["rec"], "on")  # game says no SSR
        self.assertEqual(h["effects"]["taa"], {"rec": "on", "reason": "override", "feature": None,
                                               "unverified": False})
        self.assertTrue(h["effects"]["refrakt_ssr"]["unverified"])  # unverified game

    def test_engine_fallback_and_unknown(self):
        h = self.look(exe="eng_launcher")
        self.assertEqual((h["matched"], h["engine"], h["key"]), ("engine", "eng", None))
        self.assertEqual(h["effects"]["ssao"]["rec"], "on")
        self.assertIsNone(self.look(appid=999, exe="nothing"))
        self.assertIsNone(G.lookup_hints(appid=100, db={}))

    def test_detect_engine(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(G.detect_engine(d))
            write(Path(d) / "hl2.exe", b"MZ")
            self.assertEqual(G.detect_engine(d), "source1")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "Engine" / "Binaries").mkdir(parents=True)
            self.assertEqual(G.detect_engine(d), "ue4")
        with tempfile.TemporaryDirectory() as d:
            write(Path(d) / "Game_Data" / "globalgamemanagers", b"")
            self.assertEqual(G.detect_engine(d), "unity")

    def test_shipped_file_is_consistent(self):
        root = _DIR.parent
        db = G.load_hints(root / "data" / "game_hints.json")
        known = {e["name"] for e in json.loads((root / "shaders/effects/effects.json").read_text())["effects"]}
        for effs in db["feature_effects"].values():
            self.assertTrue(set(effs) <= known, set(effs) - known)
        for key, g in db["games"].items():
            self.assertTrue(key.isdigit(), key)
            g = {**db["games"].get(g.get("same_as"), {}), **g}
            self.assertTrue(g.get("engine") is None or g["engine"] in db["engines"], key)
            self.assertTrue(set(g.get("features", {})) <= set(db["feature_titles"]), key)
            self.assertTrue(set(g.get("recommend", {})) <= known, key)
        h = G.lookup_hints(appid=1091500, db=db)
        self.assertEqual(h["effects"]["refrakt_ssr"]["rec"], "off_unless")
        self.assertEqual(h["effects"]["taa"]["rec"], "off")

    def test_warnings(self):
        orig = G.lookup_hints
        try:
            G.lookup_hints = lambda *a, **k: orig(*a, **{**k, "db": HINTS_DB})
            w = G.hint_warnings("steam_100", ["refrakt_ssr", "taa", "bloom", "sharpen"], "Realism")
        finally:
            G.lookup_hints = orig
        self.assertEqual(len(w), 2)
        self.assertIn("preset 'Realism' enables refrakt_ssr", w[0])
        self.assertIn("Menu > SSR", w[0])
        self.assertIn("taa", w[1])


if __name__ == "__main__":
    unittest.main()

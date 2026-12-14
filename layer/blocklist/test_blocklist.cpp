// SPDX-License-Identifier: MIT-0
// Unit tests for the injection blocklist (pure logic, fake directory probe).
#include "blocklist.h"

#include <sys/stat.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>

using namespace refrakt::blocklist;

static int g_fail = 0;
#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); \
      ++g_fail;                                                                  \
    }                                                                            \
  } while (0)

static std::map<std::string, std::vector<std::string>> g_fs;
static std::vector<std::string> fakeDirs(const std::string& d) {
  auto it = g_fs.find(d);
  return it == g_fs.end() ? std::vector<std::string>{} : it->second;
}
static bool blocked(const Facts& f) { return evaluate(f, fakeDirs).blocked; }

int main() {
  CHECK(integrityOk());
  CHECK(normalizeExeName("C:\\Games\\RobloxPlayerBeta.EXE") == "robloxplayerbeta");
  CHECK(normalizeExeName("/usr/bin/vkcube") == "vkcube");
  CHECK(winePathToUnix("Z:\\home\\u\\x.exe", "/p") == "/p/dosdevices/z:/home/u/x.exe");
  CHECK(winePathToUnix("/usr/bin/x", "/p").empty());

  Facts none;
  none.exeNames = {"/usr/bin/vkcube"};
  none.dirs = {"/usr/share/games/foo/bin"};
  none.steamAppIds = {440};
  none.env = {"HOME=/home/u"};
  CHECK(!blocked(none));

  { Facts f; f.flatpakIds = {"org.vinegarhq.Sober"}; CHECK(blocked(f)); }
  { Facts f; f.exeNames = {"Z:\\x\\RobloxPlayerBeta.exe"}; CHECK(blocked(f)); }
  { Facts f; f.exeNames = {"sober"}; CHECK(blocked(f)); }
  { Facts f; f.exeNames = {"fortniteclient-w"}; CHECK(!blocked(f)); }  // 16 chars: not comm
  { Facts f; f.exeNames = {"valorant-win64-"}; CHECK(blocked(f)); }   // 15-char comm prefix
  { Facts f; f.steamAppIds = {252490}; CHECK(blocked(f)); }
  { Facts f; f.env = {"PROTON_EAC_RUNTIME=/x/runtime"}; CHECK(blocked(f)); }
  { Facts f; f.env = {"PROTON_EAC_RUNTIME="}; CHECK(!blocked(f)); }
  { Facts f; f.mappedPaths = {"/g/easyanticheat_x64.so"}; CHECK(blocked(f)); }
  { Facts f; f.mappedPaths = {"/g/libBEClient_x64.so"}; CHECK(blocked(f)); }
  // online-only titles and more anti-cheats (2026-12-09 additions)
  for (uint32_t id : {3513350u, 1422450u, 570u, 730u, 1172470u, 2357570u, 359550u, 2767030u, 1085660u})
    { Facts f; f.steamAppIds = {id}; CHECK(blocked(f)); }
  for (const char* e : {"Z:\\WW\\Client\\Binaries\\Win64\\Client-Win64-Shipping.exe", "GenshinImpact.exe",
                        "StarRail.exe", "ZenlessZoneZero.exe", "project8.exe", "dota2", "Overwatch.exe"})
    { Facts f; f.exeNames = {e}; CHECK(blocked(f)); }
  for (const char* m : {"/g/ACE-Base64.sys", "/g/SGuard64.dll", "/g/mhyprot3.sys", "/g/xhunter1/x3.xem", "/g/npggNT.des"})
    { Facts f; f.mappedPaths = {m}; CHECK(blocked(f)); }
  g_fs["/games/steamapps/common/Bar"] = {"AntiCheatExpert", "Binaries"};
  { Facts f; f.dirs = {"/games/steamapps/common/Bar/Binaries/Win64"}; CHECK(blocked(f)); }
  // single-player / modding titles stay allowed
  for (uint32_t id : {440u, 4000u, 220u, 1091500u}) { Facts f; f.steamAppIds = {id}; CHECK(!blocked(f)); }

  g_fs["/games/steamapps/common/Foo"] = {"EasyAntiCheat", "Binaries"};
  { Facts f; f.dirs = {"/games/steamapps/common/Foo/Binaries/Win64"}; CHECK(blocked(f)); }
  { Facts f; f.dirs = {"/games/steamapps/common/Foo/Binaries/Win64/a/b/c"}; CHECK(!blocked(f)); }
  g_fs["/a"] = {"BattlEye"};
  { Facts f; f.dirs = {"/a/b/c"}; CHECK(!blocked(f)); }  // never scans shallower than depth 3

  // command line parsing
  {
    Facts f = gatherCommand({"flatpak", "run", "--branch=stable", "org.vinegarhq.Sober"}, {});
    CHECK(blocked(f));
  }
  { CHECK(blocked(gatherCommand({"steam", "-applaunch", "359550"}, {}))); }
  { CHECK(blocked(gatherCommand({"xdg-open", "steam://rungameid/1172470"}, {}))); }
  {
    Facts f = gatherCommand({"/x/reaper", "SteamLaunch", "AppId=578080", "--", "/x/proton", "run", "a.exe"}, {});
    CHECK(blocked(f));
  }
  { CHECK(blocked(gatherCommand({"env", "-u", "X", "SteamAppId=730", "/usr/bin/true"}, {}))); }
  { CHECK(blocked(gatherCommand({"/usr/bin/true"}, {"PROTON_BATTLEYE_RUNTIME=/r"}))); }
  { CHECK(!blocked(gatherCommand({"/usr/bin/true", "--x"}, {"PATH=/usr/bin"}))); }
  {
    Facts f = gatherCommand({"wine", "C:\\Games\\Foo\\RustClient.exe"}, {"WINEPREFIX=/w"});
    CHECK(blocked(f));
  }

  // Steam AppID / compatdata -> installed folder via libraryfolders.vdf + appmanifest
  {
    char tmpl[] = "/tmp/refrakt-bl-XXXXXX";
    const char* t = ::mkdtemp(tmpl);
    CHECK(t != nullptr);
    if (t) {
      std::string home = std::string(t) + "/home";
      std::string lib2 = std::string(t) + "/games/lib2";
      for (std::string d : {home, home + "/.local", home + "/.local/share", home + "/.local/share/Steam",
                            home + "/.local/share/Steam/steamapps", std::string(t) + "/games", lib2,
                            lib2 + "/steamapps"})
        ::mkdir(d.c_str(), 0700);
      std::ofstream(home + "/.local/share/Steam/steamapps/libraryfolders.vdf")
          << "\"libraryfolders\"\n{\n\t\"0\"\n\t{\n\t\t\"path\"\t\t\"" << lib2
          << "\"\n\t\t\"apps\"\n\t\t{\n\t\t\t\"999001\"\t\t\"1\"\n\t\t}\n\t}\n}\n";
      std::ofstream(lib2 + "/steamapps/appmanifest_999001.acf")
          << "\"AppState\"\n{\n\t\"appid\"\t\t\"999001\"\n\t\"installdir\"\t\t\"Foo Game\"\n}\n";
      const std::string game = lib2 + "/steamapps/common/Foo Game";
      std::vector<std::string> got = steamInstallDirs(999001, {"HOME=" + home});
      CHECK(got.size() == 1 && got[0] == game);
      CHECK(steamInstallDirs(999002, {"HOME=" + home}).empty());
      g_fs[game] = {"EasyAntiCheat"};
      CHECK(blocked(gatherCommand({"steam", "-applaunch", "999001"}, {"HOME=" + home})));
      CHECK(blocked(gatherCommand({"xdg-open", "steam://rungameid/999001"}, {"HOME=" + home})));
      CHECK(blocked(gatherCommand({"/x/proton", "run", "C:\\x.exe"},
                                  {"HOME=" + home, "STEAM_COMPAT_DATA_PATH=" + lib2 + "/steamapps/compatdata/999001"})));
      g_fs.erase(game);
      CHECK(!blocked(gatherCommand({"steam", "-applaunch", "999001"}, {"HOME=" + home})));
      std::string rm = std::string("rm -rf '") + t + "'";
      if (std::system(rm.c_str()) != 0) std::fprintf(stderr, "cleanup failed\n");
    }
  }

  if (g_fail) std::fprintf(stderr, "%d failure(s)\n", g_fail);
  return g_fail ? 1 : 0;
}

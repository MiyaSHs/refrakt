// SPDX-License-Identifier: MIT-0
#include "check.h"

#include <refrakt/profile.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>

#include <sys/stat.h>
#include <unistd.h>

using namespace refrakt;

static void ids()
{
    CHECK_EQ(sanitizeProfileId("Game Name.EXE"), std::string("game_name.exe"));
    CHECK_EQ(sanitizeProfileId("../etc/passwd"), std::string("_etc_passwd"));
    CHECK_EQ(sanitizeProfileId("org.vinegarhq.Sober"), std::string("org.vinegarhq.sober"));

    ProfileIdentity w;
    w.steamAppId = "730";
    w.flatpakId = "com.example.Game";
    w.exe = "C:/games/Foo.exe";
    auto c = profileCandidates(w);
    CHECK(c == (std::vector<std::string>{"steam_730", "730", "com.example.game", "foo"}));

    w.explicitId = "MyGame";
    c = profileCandidates(w);
    CHECK(c == std::vector<std::string>{"mygame"});
}

static void merge()
{
    Config base = parseConfig(R"(
[general]
enabled = true
chain = sharpen, vignette, split_view
fps_limit = 0
[effect.sharpen]
strength = 0.5
[effect.vignette]
radius = 0.8
)");
    Config prof = parseConfig(R"(
[general]
chain_add = late_warp
chain_remove = vignette
[effect.sharpen]
strength = 0.9
[effect.late_warp]
fov = 90
sens = 2.5
)");
    std::vector<std::string> w;
    Config m = mergeProfile(base, prof, &w);
    CHECK(w.empty());
    CHECK(m.chain == (std::vector<std::string>{"sharpen", "split_view", "late_warp"}));
    CHECK_EQ(m.effectParams["sharpen"]["strength"], 0.9f);
    CHECK_EQ(m.effectParams["vignette"]["radius"], 0.8f);  // untouched section kept
    CHECK_EQ(m.effectParams["late_warp"]["fov"], 90.f);
    CHECK_EQ(m.effectParams["late_warp"]["sens"], 2.5f);

    Config prof2 = parseConfig("[general]\nchain = taa\nenabled = false\n");
    Config m2 = mergeProfile(base, prof2);
    CHECK(m2.chain == std::vector<std::string>{"taa"});
    CHECK(!m2.enabled);

    // Empty profile = base.
    CHECK(mergeProfile(base, Config{}) == base);
}

static void watcher()
{
    char tmpl[] = "/tmp/refrakt_profile_XXXXXX";
    const char* dir = mkdtemp(tmpl);
    CHECK(dir != nullptr);
    if (!dir) return;
    const std::string d = dir;
    ::mkdir((d + "/profiles").c_str(), 0700);
    {
        std::ofstream(d + "/refrakt.ini") << "[general]\nchain = sharpen\n";
        std::ofstream(d + "/profiles/steam_42.ini") << "[general]\nchain_add = late_warp\n";
    }
    ::setenv("REFRAKT_CONFIG", (d + "/refrakt.ini").c_str(), 1);
    ::unsetenv("REFRAKT_PROFILE_DIR");
    CHECK_EQ(profileDir(), d + "/profiles");
    LayeredConfigWatcher lw(d + "/refrakt.ini", {"nope", "steam_42"});
    CHECK(lw.current().chain == (std::vector<std::string>{"sharpen", "late_warp"}));
    CHECK_EQ(lw.activeProfile(), d + "/profiles/steam_42.ini");

    LayeredConfigWatcher none(d + "/refrakt.ini", {"nope"});
    CHECK(none.current().chain == std::vector<std::string>{"sharpen"});

    std::remove((d + "/profiles/steam_42.ini").c_str());
    std::remove((d + "/refrakt.ini").c_str());
    ::rmdir((d + "/profiles").c_str());
    ::rmdir(d.c_str());
}

int main()
{
    ids();
    merge();
    watcher();
    return finish("profile");
}

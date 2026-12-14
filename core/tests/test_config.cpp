// SPDX-License-Identifier: MIT-0
#include "check.h"

#include <refrakt/config.h>

#include <refrakt/cnum.h>

#include <chrono>
#include <clocale>
#include <cstdio>
#include <fstream>
#include <thread>

#include <unistd.h>

using namespace refrakt;

static void basic()
{
    const char* ini = R"(
; top comment
[general]
enabled = true
order = auto            ; or manual
chain = taa, sharpen, vignette
fps_limit = 0
low_latency = nv_sleep  # inline hash
smooth_motion = yes
[effect.sharpen]
strength = 0.6
enabled = off
[Effect.Vignette]
radius = 1.5e-1
[custom]
foo = bar baz
)";
    std::vector<std::string> w;
    Config c = parseConfig(ini, &w);
    CHECK(w.empty());
    CHECK(c.enabled);
    CHECK(!c.manualOrder);
    CHECK_EQ(c.chain.size(), 3u);
    CHECK(c.chain.size() == 3 && c.chain[0] == "taa" && c.chain[1] == "sharpen" && c.chain[2] == "vignette");
    CHECK_EQ(c.fpsLimit, 0.0);
    CHECK(c.lowLatency == LowLatency::NvSleep);
    CHECK(c.smoothMotion);
    CHECK_EQ(c.effectParams["sharpen"]["strength"], 0.6f);
    CHECK_EQ(c.effectParams["sharpen"]["enabled"], 0.0f);
    CHECK_EQ(c.effectParams["vignette"]["radius"], 0.15f);
    CHECK(c.get("custom", "foo") == std::optional<std::string>("bar baz"));
    CHECK(c.get("general", "chain") == std::optional<std::string>("taa, sharpen, vignette"));
    CHECK(!c.get("nope", "x"));
}

static void invalid()
{
    std::vector<std::string> w;
    Config c = parseConfig("[general]\norder = sideways\nfps_limit = -3\nlow_latency=max\nenabled=maybe\n"
                           "garbage line\n[broken\n[effect.x]\nk = notanumber\n",
                           &w);
    CHECK(!c.manualOrder);
    CHECK_EQ(c.fpsLimit, 0.0);
    CHECK(c.lowLatency == LowLatency::Auto);  // invalid value keeps the default
    CHECK(c.enabled);
    CHECK_EQ(w.size(), 7u);
    CHECK(anyContains(w, "line 2"));

    Config m = parseConfig("[general]\r\norder = MANUAL\r\nchain = a b,,c\r\nfps_limit = 141.5\r\nlow_latency = limiter\r\n");
    CHECK(m.manualOrder);
    CHECK(m.chain == (std::vector<std::string>{"a", "b", "c"}));
    CHECK_EQ(m.fpsLimit, 141.5);
    CHECK(m.lowLatency == LowLatency::Limiter);

    Config empty = parseConfig("");
    CHECK(empty == Config{});
    CHECK(empty.lowLatency == LowLatency::Auto);
    CHECK(parseConfig("[general]\nlow_latency = auto\n").lowLatency == LowLatency::Auto);
    CHECK(parseConfig("[general]\nlow_latency = off\n").lowLatency == LowLatency::Off);
}

static void watcher()
{
    char tmpl[] = "/tmp/refrakt-test-config-XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    close(fd);
    std::string path = tmpl;
    {
        std::ofstream f(path);
        f << "[general]\nchain = a\n";
    }
    ConfigWatcher w(path, std::chrono::milliseconds(0));
    CHECK(w.current().chain == std::vector<std::string>{"a"});
    CHECK(!w.poll());
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    {
        std::ofstream f(path);
        f << "[general]\nchain = a, b\n";
    }
    CHECK(w.poll());
    CHECK(w.current().chain == (std::vector<std::string>{"a", "b"}));
    std::remove(path.c_str());
    CHECK(w.poll());  // file gone -> defaults
    CHECK(w.current().chain.empty());

    // interval throttling
    ConfigWatcher slow(path, std::chrono::milliseconds(1000));
    auto now = std::chrono::steady_clock::now();
    {
        std::ofstream f(path);
        f << "[general]\nchain = z\n";
    }
    CHECK(!slow.poll(now));
    CHECK(slow.poll(now + std::chrono::milliseconds(1500)));
    CHECK(slow.current().chain == std::vector<std::string>{"z"});
    std::remove(path.c_str());
}

// The layer lives in the game's process: a JVM (Minecraft) sets a ',' decimal locale.
static void decimalCommaLocale()
{
    const char* loc = nullptr;
    for (const char* l : {"pt_BR.UTF-8", "pt_BR.utf8", "de_DE.UTF-8", "de_DE.utf8", "fr_FR.UTF-8"})
        if ((loc = std::setlocale(LC_ALL, l))) break;
    std::vector<std::string> w;
    Config c = parseConfig("[effect.debug_depth]\npip_size = 0.45\n", &w);
    CHECK(w.empty());
    CHECK_EQ(c.effectParams["debug_depth"]["pip_size"], 0.45f);
    double d = 0;
    CHECK(parseDoubleFull(" 1.5e-1 ", &d) && d == 0.15);
    CHECK(!parseDoubleFull("0,5", &d));
    CHECK(formatFixed(2.5, 3) == "2.500");
    std::setlocale(LC_ALL, "C");
    if (!loc) std::fprintf(stderr, "config: no decimal-comma locale installed; checked under C only\n");
}

int main()
{
    basic();
    decimalCommaLocale();
    invalid();
    watcher();
    return finish("config");
}

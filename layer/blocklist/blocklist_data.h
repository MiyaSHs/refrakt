// SPDX-License-Identifier: MIT-0
// Built-in injection blocklist (compiled in, no config/env/CLI override).
//
// Injector mode (the refrakt layer inside a game process) refuses to touch any
// process that matches here. Post mode (layer inside gamescope) is never affected.
//
// Changing this file changes kBlocklistChecksum (blocklist_checksum.h); the build
// fails (static_assert) and the layer refuses to process anything at runtime
// (checksum mismatch) until the constant is updated in the same commit.
// Entries may be added freely; removing entries is deliberately inconvenient.
#pragma once

#include <cstdint>
#include <string_view>

namespace refrakt::blocklist::data {

// Executable names: lower case, without directory and without ".exe".
inline constexpr std::string_view kExeNames[] = {
    // Roblox (Hyperion/Byfron) incl. Sober
    "robloxplayerbeta", "robloxplayerlauncher", "robloxplayerinstaller", "robloxstudiobeta",
    "robloxstudiolauncherbeta", "roblox", "sober",
    // Riot Vanguard
    "valorant", "valorant-win64-shipping", "vgc", "vgtray", "riotclientservices", "leagueclient",
    "league of legends", "leagueoflegends",
    // EasyAntiCheat
    "fortniteclient-win64-shipping", "fortnitelauncher", "r5apex", "r5apex_dx12", "rustclient",
    "deadbydaylight-win64-shipping", "eldenring", "nightreign", "start_protected_game",
    "fallguys_client", "fallguys_client_game", "marvel-win64-shipping", "naraka", "narakabladepoint",
    "huntgame", "thefinals", "discovery", "splitgate", "portalwars-win64-shipping",
    "easyanticheat", "easyanticheat_eos", "easyanticheat_eos_setup", "eac_launcher",
    "bf2042", "bf6", "throneandliberty", "tl", "newworld", "lostark", "aces",
    // BattlEye
    "tslgame", "rainbowsix", "rainbowsix_be", "rainbowsix_vulkan", "destiny2", "dayz_x64", "dayz_be",
    "arma3_x64", "arma3battleye", "escapefromtarkov", "escapefromtarkov_be", "beservice",
    "gta5", "gta5_enhanced", "gta5_be", "playgta5", "deltaforceclient-win64-shipping",
    // Ricochet (Call of Duty) / VAC
    "cod", "codhq", "blackops6", "cs2",
    // Tencent ACE / Kuro (Wuthering Waves), NetEase, HoYoverse (mhyprot / HoYoKProtect)
    "client-win64-shipping", "wuthering waves", "genshinimpact", "yuanshen", "starrail",
    "zenlesszonezero", "bh3", "oncehuman",
    // VAC / Valve online-only, Blizzard
    "project8", "deadlock", "dota2", "overwatch",
    // nProtect GameGuard / XIGNCODE3
    "pso2", "blackdesert64", "maplestory",
};

// Steam AppIDs (SteamAppId / SteamGameId / STEAM_COMPAT_APP_ID).
inline constexpr uint32_t kSteamAppIds[] = {
    252490,   // Rust
    1172470,  // Apex Legends
    578080,   // PUBG: BATTLEGROUNDS
    359550,   // Tom Clancy's Rainbow Six Siege
    381210,   // Dead by Daylight
    221100,   // DayZ
    107410,   // Arma 3
    730,      // Counter-Strike 2 (VAC)
    570,      // Dota 2 (VAC)
    1085660,  // Destiny 2
    1240440,  // Halo Infinite
    1245620,  // ELDEN RING
    2622380,  // ELDEN RING NIGHTREIGN
    1097150,  // Fall Guys
    2767030,  // Marvel Rivals
    2073850,  // The Finals
    1203220,  // NARAKA: BLADEPOINT
    271590,   // Grand Theft Auto V Legacy
    3240220,  // Grand Theft Auto V Enhanced
    1938090,  // Call of Duty (HQ)
    1517290,  // Battlefield 2042
    2807960,  // Battlefield 6
    2507950,  // Delta Force
    2357570,  // Overwatch 2
    236390,   // War Thunder
    594650,   // Hunt: Showdown 1896
    677620,   // Splitgate
    444090,   // Paladins
    386360,   // SMITE
    291550,   // Brawlhalla
    582660,   // Black Desert
    1599340,  // Lost Ark
    1063730,  // New World
    2429640,  // THRONE AND LIBERTY
    304390,   // For Honor
    1888160,  // ARMORED CORE VI
    3513350,  // Wuthering Waves (Tencent ACE)
    1422450,  // Deadlock (online-only, VAC)
    2139460,  // Once Human
    2074920,  // The First Descendant
    1172620,  // Sea of Thieves
};

// Flatpak application ids (/.flatpak-info [Application] name, FLATPAK_ID, `flatpak run <id>`).
inline constexpr std::string_view kFlatpakIds[] = {
    "org.vinegarhq.Sober",
    "org.vinegarhq.Vinegar",
    "com.roblox.Roblox",
};

// Substrings (lower case) of mapped library paths in /proc/<pid>/maps.
inline constexpr std::string_view kMappedLibSubstrings[] = {
    "easyanticheat", "battleye", "beclient", "beservice", "eac_server", "eosac",
    "vgk.sys", "vanguard", "hyperion",
    "ace-base", "anticheatexpert", "sguard", "mhyprot", "hoyokprotect", "xigncode", "x3.xem",
    "npggnt", "gamemon", "gameguard", "faceit",
};

// Directory names (lower case) next to the game executable (or up to 3 levels above).
inline constexpr std::string_view kAntiCheatDirs[] = {
    "easyanticheat", "easyanticheat_eos", "battleye", "eac", "anticheat",
    "anticheatexpert", "gameguard", "xigncode", "xigncode3", "faceit",
};

// Environment variables whose presence (non-empty) means a Proton anti-cheat runtime.
inline constexpr std::string_view kAntiCheatEnv[] = {
    "PROTON_EAC_RUNTIME", "PROTON_BATTLEYE_RUNTIME",
};

// Must-have entries: the test and the runtime integrity check refuse a list without them.
inline constexpr std::string_view kRequiredMarkers[] = {
    "org.vinegarhq.Sober", "robloxplayerbeta", "easyanticheat",
};

}  // namespace refrakt::blocklist::data

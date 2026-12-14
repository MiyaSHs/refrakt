<!-- SPDX-License-Identifier: MIT-0 -->
# refrakt-panel UI design (v2)

Goal: the easiest way to use refrakt. Pick a game, press Play. Change the
look without knowing what "GTAO" means. See at a glance whether it is working.

## Technology: Qt Quick (QML) + Qt Quick Controls, C++ backend

| Option | Verdict |
|---|---|
| Qt Widgets (v1) | Light, but hard to make it look modern: cards, a game grid, big touch-size targets and smooth reordering all fight the widget styles. |
| **Qt Quick / QML + Qt Quick Controls** | **Chosen.** Declarative, fast to iterate, looks modern, and its controls follow the system theme. With the `org.kde.desktop` style (qqc2-desktop-style, present on any Plasma install) it looks like a native KDE app; elsewhere it falls back to Fusion with the system palette. |
| Kirigami | Fits KDE, but it is a second, much larger framework. It would be a hard runtime dependency for an app that also has to start in under 100 ms from the Home key. We copy its spacing and units instead. |
| GTK4/libadwaita, Tauri/WebView, Electron | A second toolkit next to Qt (layer-shell-qt, existing code), WebView RAM cost; Electron is ruled out. |

Constraints and how they are met:

- **Native Linux, light:** one process, no web engine. The scene graph uses
  Qt's **software renderer** by default (`--gpu` for OpenGL): the panel opens
  next to a running game and must not create a GPU context that competes with
  it (or load Vulkan layers). A 480x760 window redraws in well under 1 ms of
  CPU; nothing animates while idle. Stats are polled at 1 Hz only while the
  window is visible.
- **Same IPC as before:** the panel still only edits `refrakt.ini` (re-read +
  replay + atomic write, comments kept), reads
  `$XDG_RUNTIME_DIR/refrakt/stats.json`, and uses the single-instance socket
  `refrakt-panel-<uid>` (Home key toggles it). Layer-shell overlay on Wayland
  via layer-shell-qt, same as v1.
- **Logic stays in pure C++** (`inidoc`, `presets`, `latency_logic`,
  `inject_logic` + new `ui_logic`), unit tested without a display. Game
  discovery lives in the CLI (`refrakt games`), so the command line and the
  panel see the same games and the same blocklist verdicts.
- **Licence:** our code is MIT-0. Qt (and the KDE style plugin, if present)
  is a system library loaded at run time, as in v1; nothing is vendored.

## Structure

```
+----------------------------------------------+
|  refrakt                         [ ON  ●]  ✕ |   header: master on/off
|  [ Play ]  [ Look ]  [ Settings ]            |   3 tabs
+----------------------------------------------+
|                                              |
|                page content                  |
|                                              |
+----------------------------------------------+
|  status strip (always visible, see below)    |
+----------------------------------------------+
```

### Play: game list

```
+----------------------------------------------+
| 🔍 Search games…                  [⟳]        |
| [+ Add game from folder…]                    |
|                                              |
| ┌──┐ Cyberpunk 2077                  ›       |
| │▓▓│ Steam · Proton · DX12                   |
| └──┘ [Inject ✓ real depth]                   |
| ┌──┐ Elden Ring                      ›       |
| │▓▓│ Steam · Proton · DX12                   |
| └──┘ [Overlay] ⚠ anti-cheat: no injection    |
| ┌──┐ Sober (Roblox)                  ›       |
| │▓▓│ Flatpak                                 |
| └──┘ [Overlay]                               |
+----------------------------------------------+
```

Empty state: "No games found. refrakt looks in Steam, Lutris, Heroic and
Flatpak. Add one with **Add game from folder…**". Error state: the CLI's
message plus a **Try again** button.

### Play: one game

```
+----------------------------------------------+
| ‹ Back                                       |
| ┌──────────────────────────────────────────┐ |
| │          hero art / header art           │ |
| └──────────────────────────────────────────┘ |
| Cyberpunk 2077          Steam · Proton · DX12|
|                                              |
| 1  How refrakt hooks in                      |
| (●) Inject — real depth              ★ best  |
|     Runs inside the game. Sharpest depth     |
|     effects. Vulkan / DXVK / vkd3d games.    |
| ( ) Overlay — works with any game            |
|     Runs on the finished frame; depth is     |
|     estimated by an AI model.                |
|  ⛔ Injection refused: <reason>  (if blocked)|
|                                              |
| 2  Look                                      |
| [ Natural        ≈0.8 ms ▾ ]                 |
|   "The game, a bit crisper and more solid."  |
|                                              |
| 3  Play                                      |
| Steam starts this game. Paste once into      |
| Steam > Properties > Launch options:         |
| ┌──────────────────────────────┐ [Copy]      |
| │ refrakt play -- %command%    │             |
| └──────────────────────────────┘             |
| ✓ Steam launch options are set               |
| [          ▶  Play           ]               |
+----------------------------------------------+
```

`refrakt play -- %command%` is a stable wrapper: it looks up the mode and
look remembered for this game, so changing them here never requires editing
Steam again. Non-Steam games start directly (`refrakt play -- <command>`).
The mode and look are remembered per game in `games.ini` (next to
`refrakt.ini`, same INI format; the layer never reads it).

**Add game from folder…** (ReShade-installer style): pick a folder or an
executable; `refrakt games add` finds the main executable, detects the API
(Windows exe via Proton/Wine: D3D9/11 → DXVK, D3D12 → vkd3d, all Vulkan;
native: Vulkan or OpenGL) and opens the same game page.

### Look (effects)

```
+----------------------------------------------+
| Preset  [ Natural        ≈1.3 ms ▾ ] [Save…] |
| [Import ReShade preset…] [Update shaders]    |
|                                              |
| Active effects           Order: [Auto ▾]     |
| ≡ ☑ Ambient occlusion          0.6 ms   ⌄    |
|     Contact shadows in corners and creases.  |
|     Intensity  ───────●──── 0.50  ↺          |
|     Radius     ───●──────── 0.35  ↺          |
|     [Reset effect]                           |
| ≡ ☑ Sharpen                    0.1 ms   ›    |
| ≡ ☑ Color grade                0.1 ms   ›    |
|                                              |
| [+ Add effect]                               |
|   Lighting & shadows | Color & tone |        |
|   Detail | Lens & camera | Anti-aliasing |   |
|   AI | Tools                                 |
+----------------------------------------------+
```

**Per-game hints** (`data/game_hints.json`, via `refrakt games list --json`):
for the running game, else the game last opened in Play, a box above the
effect list names the effects that double something the game already does
(e.g. Cyberpunk 2077's own TAA, SSR) with a **Recommended for this game**
button that switches just those off. Each such effect row has a small badge
("not for this game" / "game has its own") and a one-line reason, including
where to turn the game's own version off. Nothing changes without the click.

Drag the ≡ handle to reorder (switches order to Manual); **Auto** re-sorts by
stage. Every effect has a friendly name, a one-line description, a category
and its live GPU cost when a game is running ("—" otherwise). Each slider has
its own reset (↺) and the effect has **Reset effect**.

### Settings

```
+----------------------------------------------+
| Latency                                      |
| (●) Off            refrakt does not pace     |
| ( ) Cap FPS at [141]  steady frame pacing    |
| ( ) Lowest latency (NVIDIA Reflex-style)     |
| Overlay mode: frame lead [6 ms ▾]            |
| [ ] NVIDIA Smooth Motion                     |
|                                              |
| DLSS5 helper                                 |
| ● Running  /  ○ Not running: start it with … |
|                                              |
| Shaders     [Update shaders]  last result    |
| Files       refrakt.ini path, presets dir    |
+----------------------------------------------+
```

### Status strip (the redesigned home bottom bar)

v1 ended in three loose text lines (warnings, a dense stats line, "saved
…"). v2 replaces them with one compact, always-visible strip:

```
+----------------------------------------------+
| ● Cyberpunk 2077 · Inject      143 fps 7.0 ms|
| Depth: real ✓   Effects 1.8 ms   p99 9.1 ms  |
| [Natural ▾]  [Latency: Cap 141 ▾]  [ ON ● ]  |
+----------------------------------------------+
```

- Line 1: live dot (green = running, grey = no game), game name and mode
  (from `session.json` / `stats.json`), fps and frame time.
- Line 2: depth source (**real** in Inject, **estimated (AI)** in Overlay)
  with health (✓, or ⚠ + reason when the depth service is missing or the
  layer warns), total effect cost, p99 frame time.
- Line 3: quick preset switcher, latency mode switcher, on/off toggle.
- No game running: "No game running. Pick one in Play." and the quick
  controls stay usable (they edit `refrakt.ini`).
- Warnings collapse into one "⚠ 2 warnings" chip that expands on click.
- A transient toast ("Saved", "Preset Natural loaded") replaces the old
  "saved /path" line.

## Look and feel

- Spacing: 4 px grid (4/8/12/16/24), cards with 8 px radius.
- Colours only from the system palette (window, base, text, highlight,
  mid) plus three state colours (ok green, warn amber, error red) tuned for
  both dark and light; the panel follows the system dark/light theme live.
- Fonts: the system font size; headings 1.3x, captions 0.9x (never smaller).
- Every empty and error state says what happened and what to do next.
- Keyboard: Esc / Home closes; Tab order follows reading order.

## Screens captured by `--selftest --screenshot`

`refrakt-panel --selftest --screenshot FILE [--page play|game|look|settings]
[--theme dark|light]` renders a page offscreen and saves it; QA shots go to
`$REFRAKT_QA_DIR/ui/`.

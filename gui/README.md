<!-- SPDX-License-Identifier: MIT-0 -->
# refrakt-panel

Qt Quick (QML) app with three tabs and a status strip; design and the
technology choice are in `docs/ui-design.md`.

- **Play**: every installed game (Steam incl. Proton, Lutris, Heroic,
  Flatpak games such as Sober, desktop entries, and games added with
  **Add game from folder…**), each with its mode (Inject / Overlay), look
  and a Play button. Game discovery, API detection, anti-cheat checks and
  launching are done by the CLI (`refrakt games list|add|set|remove|launch`,
  `refrakt play`); the panel shows its JSON. Steam games get the stable
  launch option `refrakt play -- %command%` with a copy button.
- **Look**: preset (with GPU cost from the preset header; presets that use
  an effect which is not installed, e.g. a from-author pack not fetched yet,
  a curated entry that failed its compile check or a built-in this build
  lacks such as dlss_dlaa, are hidden until it is: the rule lives in the CLI,
  the panel reads `refrakt preset list --json --all` at start and after
  Update shaders / import / save; the active look stays listed and names
  what is missing), Save (always asks for a name, prefilled with your
  look's name or "<Built-in> (custom)"; built-in names, None included, are
  refused case-insensitively and never written; the name of one of your own
  looks replaces it, same rules as `refrakt preset save NAME`)/Delete,
  optional heavy parts (a preset's `[preset] optional` list, e.g. SSGI or
  DLSS 5: choosing such a look opens a small non-blocking popup with one
  checkbox per part, its cost at the current output resolution and, greyed,
  the reason it is unavailable; "Don't ask again" and an **Options…** button
  on the preset row to change it later; same choice as `refrakt preset apply
  NAME --with/--without`),
  **Import ReShade preset…** (`refrakt preset import FILE --apply`),
  **Update shaders** (`refrakt shaders update`), the effect list (toggle,
  drag ≡ / press-and-hold to reorder, Alt+↑↓ or Enter on ≡ for the keyboard;
  a drag in auto order switches to your own order, ⚙ settings) and every effect by category. The
  selected effect's settings open in a full-width pane at the bottom of the
  tab (`EffectSettings.qml`, own scroll area with a visible scrollbar, wheel,
  PageUp/PageDown, keyboard focus scrolls into view; the divider can be
  dragged). Each setting (`ParamRow.qml`) shows its full name, value with
  unit, range, a one-line description and the default; hover / focus or `?`
  shows the longer help. Settings are grouped by their effects.json `group`
  (Strength, Look, Quality, Inputs; Advanced and Debug collapsed), with reset
  per setting and "Reset all" per effect. Nothing is elided: texts wrap.
- **Settings**: latency (`latency_logic.h`), frame lead, Smooth Motion,
  DLSS5 helper status (`refrakt dlss5 status --json`), shaders, file paths.
- **Status strip**: game + mode (`session.json`), fps / frame time, depth
  source and health, effect cost, warnings, quick look / latency / on-off.

Opened by the Home key (KDE global shortcut set by `refrakt install`):
overlay layer surface (layer-shell-qt) at the top right, most of the screen
height and ~40 % of its width (560-960 px); drag its left edge to resize;
running it again closes it (single instance via QLocalServer
`refrakt-panel-<uid>`). `refrakt-panel --window` opens a normal resizable
window (~55 % x 90 % of the screen, two-pane Play layout when wide). Both
sizes are remembered in `~/.config/refrakt/refrakt-panel.conf` (never in
refrakt.ini); `--size` is not remembered. Rendering uses Qt's software scene graph unless `--gpu`.
Style: `org.kde.desktop` on a KDE session, Fusion elsewhere; colours follow
the system palette (dark/light).

Config I/O is unchanged from v1: only `refrakt.ini` is edited (re-read,
replay, atomic write; comments kept). Panel-only keys: `[panel] preset`
(the look last chosen), `options.<Preset>` (enabled optional parts, shared
with the CLI) and `ask.<Preset>` (false = don't show the options popup), `rows` (effects switched off but kept in the list),
`fps_cap`. Per-game mode/look live in `games.ini` (written by the CLI).

Headless checks:

```
QT_QPA_PLATFORM=offscreen refrakt-panel --selftest
QT_QPA_PLATFORM=offscreen refrakt-panel --selftest --page game --game steam_1091500 \
    --theme dark --screenshot shot.png [--window | --size 480x1320] [--games-json FILE]
```

`--page` is one of play, game, add (effect picker), look, effects (first
effect's settings open), settings; `--effect NAME [--open-all]` opens that
effect's settings (every section). `--check-text` opens every effect's
settings with all sections and exits 4 if a visible text is elided, wider
than its box or cut off, or a built-in setting has no description. The
selftest exits 2 on QML warnings; meson runs it for every page with
`tests/games.json` and the text check at 560x1000, 480x800 and 1040x900
(`suite gui`).

GPU gate: the panel reads `refrakt gpu --json` (cli/refrakt.py
`gpu_capabilities`; rules in `ui_logic.h` `effectGate` / `settingAvailable`).
AI depth needs an NVIDIA GPU for now (Vulkan inference backend in progress):
elsewhere the AI depth switches and depth model are greyed out, Overlay-mode
effects that need depth are disabled with the reason, optional-depth effects
say they run without depth, Inject mode keeps every engine-depth effect.
DLSS/DLAA, DLSS5, Lowest latency (NV sleep), Smooth Motion and NVIDIA files
are greyed out without an NVIDIA GPU. `--gpu-vendor nvidia|amd|intel|none`
(or `REFRAKT_GPU_VENDOR`) mocks it; `--expect-disabled NAMES` checks it in
the selftest.

Setting texts live in `shaders/effects/effects.json` next to each param:
`label`, `desc` (one line), `help` (longer), `unit`, `scale` (display only,
e.g. 100 with `%`), `group` and `choices` (names of the values of a mode
setting, shown as a drop-down); an effect's `help` is the overview at the
top of its settings. Written from the shader / effect code.

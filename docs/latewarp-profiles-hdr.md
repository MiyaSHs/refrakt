<!-- SPDX-License-Identifier: MIT-0 -->
# Late warp, per-game profiles, HDR

## Per-game profiles
`~/.config/refrakt/profiles/<id>.ini` (or `<dir of $REFRAKT_CONFIG>/profiles`,
or `$REFRAKT_PROFILE_DIR`) is merged over `refrakt.ini`; both hot-reload.
The layer tries these ids in order and uses the first file that exists:
`$REFRAKT_PROFILE` (set by `refrakt run` for gamescope; if it is set, nothing
else is tried), `steam_<AppID>` / `<AppID>` (`SteamAppId`/`SteamGameId`),
`$FLATPAK_ID`, and the exe name (lower-case, `.exe` stripped). Ids are
lower-cased and anything outside `[a-z0-9._-]` becomes `_`.

`refrakt run` works the id out from the command: a Steam AppID (from the env,
`steam://rungameid/N`, or `-applaunch N`) becomes `steam_N`; `flatpak run`
uses the app id; otherwise the first `*.exe` argument or the first real program
is used, skipping wrappers such as wine, proton, env and gamemoderun.
`--profile ID` overrides this.

A profile key replaces the same key in the base file. `[general]` also takes
`chain_add` and `chain_remove`:
```ini
; profiles/steam_730.ini
[general]
chain_add = late_warp
[effect.late_warp]
fov = 106          ; horizontal unless fov_vertical = 1 (only shapes the warp)
; calib = 1        ; manual scale instead of the measured one:
; sens = 1.8
; yaw = 0.022      ; degrees per count (Source m_yaw)
```

## late_warp
`late_warp` is a C++ effect in the FinalLook stage that runs right before
`split_view`. It works like Reflex 2: when the frame is presented, it takes
the mouse motion that the frame does not show yet, turns it into yaw and
pitch, and re-projects the frame with `H = K R K^-1` (pinhole camera).

**Measured, not guessed (since 2026-12-10).** The first version used the
motion of the whole last present interval and a fixed 0.022 degrees per count.
In post mode that over-shifts badly: a game running at 240 fps (Roblox/Sober)
hands gamescope a frame that already contains most of the last 16.7 ms of
motion, and every game maps counts to degrees differently. It also warped
while the game showed a free cursor. Now:

- **Auto calibration** (`calib = 0`, default). Every frame, a 192 px wide luma
  copy is read back a few frames later. Consecutive frames are matched (global
  translation, coarse-to-fine, sub-pixel), and the image motion is fitted
  against the mouse counts over the last ~6 s of moving frames:
  `shift = gain * counts in [t_prev - L, t - L]`, for every L from 0 to 100 ms.
  The best L is the game's input-to-frame latency, measured where the warp
  runs. The warp then applies the counts of `[now - L, now]` times the gain.
  Until it has 12 good samples (r2 >= 0.6), it does not warp at all.
  `refrakt` logs `late_warp: calibrated, gain ..., latency ... ms`.
- **Capture gate** (`gate = 0`, default). The warp only runs while recent
  frames confirm that the image follows the mouse. A frame where the mouse
  moved but the image did not (free cursor, menu, map, chat) turns it off at
  once. A right or middle button change or a wheel step also turns it off until
  two frames confirm it again (Roblox: right-drag turns the camera, the wheel
  zooms into first person). `gate = 1` always warps once calibrated;
  `gate = 2` warps only while the right button is held (Roblox classic camera
  without shift lock).
- **Safety.** At most `max_deg` (2.5 degrees) per frame. With `edge_fade = 1`
  (default) the displacement fades to zero towards the frame border, so the
  uncovered edge is a slightly stretched band instead of smeared or black
  pixels. Frames that do not match (scene cuts, flat images, very fast turns)
  give no sample and do not change the gate. A resolution change resets
  everything.
- **Manual** (`calib = 1`): `counts * sens * yaw|pitch` degrees with the
  profile's FOV, as before; the latency is still the measured one when
  available, else `latency_ms`, else half a present interval. The gate still
  applies (it uses the manual scale for its predictions).

The other params: `fov`/`fov_vertical` shape the warp (perspective) but no
longer its size in auto mode; `edge` picks clamp / mirror / black when
`edge_fade = 0`; `overscan` (>1) crops slightly. With no motion (or the gate
closed), nothing is dispatched except the tiny luma pass (~0.01 ms).

Synthetic test (`effects/latewarp/tests/test_latewarp_sim.cpp`, `meson test
latewarp_sim -v`): a game at 240 fps with 6 ms render latency composited at
60 Hz; mean warp error at 4K drops from 13.8 px (old; 8.9 px without any warp)
to 0.5 px; with a free cursor the old version shifted every frame, the new one
stops within ~9 frames when the cursor is freed without a button/wheel event
(keyboard shift-lock toggle) and never warps while the cursor is free from the
start. Debug: `REFRAKT_LATEWARP_DUMP=DIR` writes the first 32 luma frames as
PGM; `REFRAKT_LOG_LEVEL=debug` logs the counters every 300 frames.

Input: evdev `/dev/input/event*` devices that have REL_X and REL_Y, read in a
background thread. Devices are never grabbed. Each motion report is stored
with its CLOCK_MONOTONIC timestamp in a lock-free history. This needs read
access to the event nodes, which usually means membership of the `input` group
(`id -nG`). Without that access, the layer logs a warning and the effect does
nothing. `REFRAKT_LATEWARP_FAKE="dx/s,dy/s"` feeds synthetic motion for tests.

Device filter (`[input]` in refrakt.ini or a profile, hot reloaded):

```ini
[input]
mouse = auto        ; auto: only the most active mouse feeds motion (default)
                    ; all: sum every mouse; or name substrings: "logitech, razer"
```

`auto` keeps a decaying activity score per mouse (1 s time constant); the
selected mouse keeps the lead until it has been idle for 250 ms while another
one moves, or another one is 4x as active. Names are matched case-insensitively
against the evdev device name (`refrakt` logs "input: reading mouse ..." per
device). The same reader (effects/latewarp/src/input_evdev.cpp) feeds the .fx
mouse/key uniforms, see docs/fx.md.

Limits: if the game runs below the display rate, gamescope shows the same
game frame more than once; repeated frames are skipped for calibration, but
the warp cannot tell a repeat from a new frame when it runs, so it
under-compensates on repeats. Camera roll and translation are not handled, a
third-person character orbiting at the centre is warped with the background,
and the HUD is warped along with the scene. A cursor freed by a key the gate
cannot see (Roblox shift lock off, Esc) is caught from the image only, a few
frames late (bounded by `max_deg`). Mouse acceleration in the game breaks the
linear fit (r2 drops, no warp).

## HDR
The layer classifies each swapchain by `(format, colour space)`
(`layer/src/hdr.cpp`):
- SRGB_NONLINEAR: SDR, unchanged (`WorkingSpace::DisplaySdr`).
- HDR10_ST2084 with A2B10G10R10, A2R10G10B10 or RGBA16F: `copy_in` decodes PQ
  and converts BT.2020 to linear BT.709 scRGB (1.0 = 80 nits). `copy_out`
  does the reverse.
- EXTENDED_SRGB_LINEAR with RGBA16F: already scRGB, copied without a clamp.
- Any other colour space is treated as SDR, with a log line.

Effects can read `FrameContext::workingSpace`. Generic shaders get the same
value as specialisation constant 100: `RFX_WORKING_SPACE`, `rfx_is_hdr()`,
and the helpers `rfx_to_display()` / `rfx_from_display()` in
`refrakt_common.glsl`. The existing shaders have not been adapted yet; they
still assume 0..1.

### Layer order and gamescope's WSI layer

Inside gamescope an app's HDR10 / scRGB swapchain goes through
`VK_LAYER_FROG_gamescope_wsi` (implicit, `ENABLE_GAMESCOPE_WSI=1`), which hands
`SRGB_NONLINEAR` down to the driver. refrakt sees the real colour space only
when it is above that layer. Measured (2026-12-09, loader callstack + latency
app `--hdr10` in gamescope `--hdr-enabled --hdr-debug-force-output`): the
installed manifest (`~/.local/share/vulkan/implicit_layer.d`, searched before
`/usr/share`) and the dev manifest via `VK_ADD_IMPLICIT_LAYER_PATH` are both
above it -> `hdr10-pq`. Enabled through `VK_INSTANCE_LAYERS` (explicit layers
come after every implicit one) refrakt is below it and sees `sdr`. The layer
detects that at `vkCreateInstance` (walks the loader's layer links below it and
looks for the WSI library with `dladdr`), logs a warning, and
`REFRAKT_HDR_COLORSPACE=hdr10|scrgb` makes it treat 10-bit / RGBA16F swapchains
as HDR10 / scRGB. meson test `layer_load_order` checks the order with vulkaninfo.

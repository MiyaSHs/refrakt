<!-- SPDX-License-Identifier: MIT-0 -->
# Nested gamescope: glitches under the parent's direct scanout

## Symptom

`refrakt run` with the patched gamescope (`--backend wayland -f`, so every frame
is composited because the hook forces it) on KDE Plasma 6 / NVIDIA, 4K 60 Hz:
while the gamescope window is fullscreen, focused and nothing is on top of it,
the lower part of the screen shows blocky purple/black corruption and shifted
strips; the top rows are fine. With anything on top (refrakt's panel), when
unfocused, or when windowed (Super+F) it is fine.

## What is known

- Fullscreen + opaque + nothing above means KWin scans gamescope's `wl_buffer`
  out directly. In `/sys/kernel/debug/dri/0/state` the primary plane alternates
  between KWin's own AB30 buffers and gamescope's 3 XB30 3840x2160 output
  images (NVIDIA block-linear modifier). So the glitch only appears while KWin
  scans out gamescope's output images.
- Gamescope composites into a fixed ring of 3 output images
  (`g_output.outputImages`) and waits on the CPU for each composite before it
  commits (`vulkan_wait` in `CWaylandConnector::Present`). The buffer content
  is therefore complete at commit time.
- Stock gamescope counted a buffer as free on `wl_buffer.release` and attached
  it with implicit sync only. NVIDIA has no implicit dma-buf sync, so nothing
  stopped a reuse that came too early.
- Patch 0003 alone (spare image whenever `wl_buffer.release` had not arrived)
  did not help: no 4th buffer ever appeared, so KWin had released each buffer
  before gamescope reused it. Either KWin's implicit-sync release for a scanned-out
  buffer comes before scanout really ends, or the implicit-sync scanout path on
  NVIDIA is broken in some other way. Not proven; it cannot be reproduced in
  `kwin_wayland --virtual`, which never scans out directly.

## Fix: patches 0003 + 0004

0004 moves gamescope onto the path NVIDIA's own Vulkan WSI uses with KWin:
explicit sync (`linux-drm-syncobj-v1`). Every dmabuf it attaches gets:

- an acquire point that is signalled on the CPU right away. This adds no
  wait and no latency, because the composite was already waited for;
- a per-buffer release point. The buffer counts as in use until KWin signals
  that point (polled at the start of each Present). `wl_buffer.release` is
  ignored for these buffers.

0003: before compositing into output image `nOutImage`, if that image is
still in use, a free spare is swapped into the slot (at most 4 spares, no
waiting). Each allocation logs `output image N still in use, adding spare M`.
With 0004 this now tracks KWin's real release point.

Turn 0004 off with `gamescope_wayland_explicit_sync=false` (it must be
`false`, not `0`: the Lua override treats 0 as true).

Test with the private build:

    REFRAKT_GAMESCOPE=$HOME/.cache/refrakt/scanout-fix/prefix/bin/gamescope \
      refrakt run -- flatpak run org.vinegarhq.Sober

Smoke test (hidden `kwin_wayland --virtual`, vkcube, hook on, 20 s): KWin
offers the protocol. Gamescope set acquire and release points on every commit
(3 release timelines, one per output image). About 57 presented frames/s, no
spares needed, no protocol errors.

## Remaining: static purple blocks (patch 0006)

With 0003 + 0004 the image no longer shifts or tears, but static purple
blocks stay in fixed screen positions under direct scanout; the rest of the
image is right, and everything is right when KWin composites.

Reasoning: KWin's composite samples the same buffers with the GPU, so the
pixels are right as the GPU sees them. Only the display engine reads them
wrong. That rules out unwritten regions, a wrong hook rect, or a bad
layout transition (all of those would show in KWin's composite too). It
points at how the memory is laid out for scanout: NVIDIA's Vulkan driver
allocates the output images with a block-linear modifier (0x300000000606014)
and gamescope writes them with compute storage writes. The driver doesn't
know they will be scanned out, unlike KWin's own GBM scanout buffers with the
same modifier. Not proven: `kwin_wayland --virtual` never scans out directly.

0006 (env `gamescope_<name>=N`, integers):

| ConVar | Default | Values |
|---|---|---|
| `refrakt_output_linear` | -1 | -1 auto (LINEAR for nested backends on NVIDIA), 1 always LINEAR, 0 host modifiers (as before) |
| `refrakt_output_clear` | 1 | 1 clear each new output image / spare once, 2 clear before every composite, 0 never |
| `refrakt_hook_process` | 1 | 0 skips refrakt's effect chain; composition stays forced |

Each new output image logs `new output image WxH format 0x.. modifier 0x..`
(0x0 = LINEAR). KWin advertises no LINEAR for XB30 but imports it. It then
either composites it or scans it out. In both cases the image is right. Test
build with 0001–0007: `~/.cache/refrakt/scanout-fix2/prefix/bin/gamescope`.

Bisect on the real session (`REFRAKT_GAMESCOPE=... refrakt run -- flatpak run org.vinegarhq.Sober`,
prefixed with): `gamescope_refrakt_output_linear=0` (blocks back = layout cause),
`... =0 gamescope_refrakt_output_clear=2` (blocks gone = unwritten memory),
`... =0 gamescope_refrakt_hook_process=0` (blocks gone = hook),
`gamescope_wayland_explicit_sync=false`. Check whether KWin scans out the
LINEAR buffer in `/sys/kernel/debug/dri/0/state` (modifier 0x0 on the primary plane).

## Fallback: `refrakt run --windowed`

Omits `-f`, so KWin composites gamescope's window instead of scanning it out.
Costs one KWin composite per frame (and the window decoration / panel stay
visible). Use it only if
0003 + 0004 do not help.

## Purple squares 2026-12-10

User report (RTX 5060 Ti, NVIDIA 620.85.02 open kernel module, KWin 6.8.3,
one 3840x2160 60 Hz HDMI output, CachyOS 7.3): Sober in our gamescope
(0001–0007, hook on, `--force-composition`) still shows static purple/black
squares in fixed screen positions, only while the window is fullscreen with
nothing on top. They can't be screenshotted. The log shows 0006 is active:
`new output image 3840x2160 format 0x30334258 modifier 0x0 (cleared)`
(0x30334258 is XB30, not XR30). So LINEAR did not fix it, and the block-linear
layout was not the cause.

Data collected without touching the session: KWin 6.8.3 (DRM backend, atomic,
GLES on NVIDIA). `nvidia_drm` has modeset=Y, fbdev=Y, color_pipeline=Y and
vblank=N. Today's logs also show `output image N still in use, adding spare M`
up to 4 spares, and `all output images are still in use, reusing one` twice
(19:41, 19:51). The AB48/XB48 "zero modifiers" errors only mean NVIDIA can't
sample 16-bit UNORM formats as dmabufs. They are harmless and unrelated.
`/sys/kernel/debug/dri/0/state` needs root, so this report doesn't confirm
whether the LINEAR buffer really is on the primary plane.

### Hypotheses, most likely first

1. **Physically scattered video memory behind gamescope's Vulkan-allocated
   output images, which the display engine scans out wrongly.** NVIDIA's Vulkan
   driver backs exportable images with non-contiguous vidmem. This is seen on
   Blackwell with 610+ drivers: in matt-schwartz's instrumentation on a 5090
   (driver not stated), gamescope's 32 MiB output buffers were registered with
   `contigSegmentSize=4096` in every corrupt session. nvidia-drm/NVKMS
   registers the dmabuf for scanout without checking contiguity. The display
   engine then "walks past the first contiguous run and starts scanning out
   unrelated allocations".
   GBM/dumb SCANOUT allocations are forced contiguous
   (`_PHYSICALITY_CONTIGUOUS` + `_ISO_YES`), which is why KWin's own buffers
   and other clients are fine. This fits every observation:
   - Only under direct scanout. KWin's composite and screenshots read through
     the GPU MMU and see the right pixels.
   - Static, fixed positions: the page map doesn't change.
   - Layout-independent, so LINEAR didn't help.
   - `--force-composition` didn't help either: the composite still lands in
     the same Vulkan-allocated images.
   - 4K: big buffers.
   - Blackwell + 620 driver.
   - Gamescope never passes a scanout hint to NVIDIA. 0007 even drops Mesa's
     WSI struct there.

   Sources: [NVIDIA forum 295314 p.2](https://forums.developer.nvidia.com/t/display-modes-above-2560x1440p-120hz-with-hdr-enabled-cause-flickering-corruption-within-gamescope-session/295314?page=2),
   [open-gpu-kernel-modules PR #1305](https://github.com/NVIDIA/open-gpu-kernel-modules/pull/1305)
   (makes `RMDisableNoncontigAlloc` work on PMA heaps. It is still open, so the
   regkey alone is inert on 620). Gamescope workarounds route scanout buffers
   through GBM: [NightHammer1000 gbm-route](https://github.com/NightHammer1000/gamescope/tree/poc/gamescope-gbm-route),
   [antheas fa6f7f2](https://github.com/antheas/gamescope/commit/fa6f7f2503c2e773acf818ad688ddd1db73df3a0).
   Open question: with LINEAR, scattered 4 KiB pages should give horizontal
   bands, not squares. Ask the user whether the blocks changed shape after
   0006 (squares before, bands now would confirm this hypothesis).
   **Fix: patch 0008 `refrakt_output_gbm`.**
2. **Gamescope overwrites a buffer KWin still holds.** 0003 caps the spares at
   4. Once all 7 images are held, gamescope logs
   `all output images are still in use, reusing one` (logged once only) and
   writes into a held buffer. This happens in the hidden KWin too, with and
   without 0008, within the 10 s runs. One reason: release points are polled
   only in `Present()`, after the next composite has already picked its image,
   so the check is one frame stale. This would cause tearing or shifted
   strips, not static squares. It is a secondary bug to fix next: poll release
   points in `vulkan_avoid_busy_output_image()`, and wait instead of reusing.
3. **The 10-bit XB30 scanout path.** KWin scans out its own AB30 buffers
   fine, so this is unlikely. A/B test: `refrakt_output_8bit=1`.
4. **KWin plane colour pipeline offload.** `nvidia_drm color_pipeline=Y`, and
   KWin 6.8 has `KWIN_DRM_USE_COLOR_PIPELINE`. A colour-op bug would be global,
   not blocky. Last resort only.

Known KWin knobs (present in the 6.8.3 binary): `KWIN_DRM_NO_DIRECT_SCANOUT`,
`KWIN_DRM_DISABLE_TRIPLE_BUFFERING`, `KWIN_DRM_NO_AMS`,
`KWIN_DRM_USE_MODIFIERS`, `KWIN_DRM_PREFER_COLOR_DEPTH`, `KWIN_USE_OVERLAYS`,
`KWIN_DRM_USE_COLOR_PIPELINE`. `KWIN_DRM_NO_DIRECT_SCANOUT=1` is the standard
workaround in KDE bugs ([509046](https://bugs.kde.org/show_bug.cgi?id=509046),
[466749](https://bugs.kde.org/show_bug.cgi?id=466749)). It only takes effect
for a new KWin, which means logging out and back in on Wayland.

### Patch 0008

| ConVar | Default | Values |
|---|---|---|
| `refrakt_output_gbm` | 0 | 1: output images and spares from `gbm_bo_create_with_modifiers2(SCANOUT \| RENDERING)` on gamescope's render node, imported into Vulkan. -1: auto (nested on NVIDIA). 0: Vulkan allocation as before. Falls back to Vulkan if GBM or the import fails. |
| `refrakt_output_8bit` | 0 | 1: nested output in XRGB8888 instead of XB30 |

NVIDIA's GBM refuses LINEAR + SCANOUT, so the GBM images are block-linear
(0x300000000606014, stride 15360 at 4K XB30). `refrakt_output_linear` does not
apply to them. Each one logs
`refrakt_output_gbm: output image WxH format .. modifier .. stride .. offset 0: imported`.
Test build (0001–0008): `~/.cache/refrakt/scanout-fix3/prefix/bin/gamescope`.
The installed binary is not touched.

Hidden check (dbus-run-session + `kwin_wayland --virtual` 1920x1080,
`--backend wayland -f --force-composition`, vkcube, muted, 10 s each):

- gbm=1: images imported, and KWin's screenshot is correct.
- gbm=1 with the hook (REFRAKT_BACKGROUND, depth off): correct.
- gbm=1 + 8bit (XR24): correct.
- gbm=0 baseline: unchanged (LINEAR).
- No Xid.

This can't show scanout. Only the real monitor can.

### A/B tests for the user, in order (each one reversible)

All on the real session, with Sober started through the CLI:

    R="REFRAKT_GAMESCOPE=$HOME/.cache/refrakt/scanout-fix3/prefix/bin/gamescope"

1. `env $R gamescope_refrakt_output_gbm=1 refrakt run -- flatpak run org.vinegarhq.Sober`.
   Expected: no squares. Check the log for `refrakt_output_gbm: ... imported`.
   If the squares are gone, hypothesis 1 is confirmed: make -1 (auto) the
   default and install.
2. If the squares stay: `env $R gamescope_refrakt_output_gbm=1 gamescope_refrakt_output_8bit=1 refrakt run ...`.
   This tests the 10-bit path.
3. `refrakt run --windowed -- ...`. KWin composites, so this should be clean.
   It is the fallback, and it confirms the problem is scanout.
4. Only if 1–3 are unclear: put `KWIN_DRM_NO_DIRECT_SCANOUT=1` in
   `~/.config/environment.d/90-refrakt-test.conf`, then log out and back in.
   Delete the file and log out again to revert. It affects every fullscreen
   app.
5. Note the shape and size of the blocks: squares vs full-width bands, and
   whether they changed after 0006.

Secondary (hypothesis 2): if shifting or tearing comes back, look for
`all output images are still in use` in the log.

## Output-image reuse while the host holds it (patch 0009, 2026-12-10)

This was hypothesis 2 above. Nested gamescope commits on its own vblank timer,
not on the host's frame callbacks. When KWin stops releasing for a while, all
images get held: the 3 output images plus 0003's 4 spares. KWin stops
releasing about 250 ms around a screenshot, and longer under GPU load (measured
with temporary instrumentation: explicit-sync release came 40–250 ms after
attach). After that, 0003 logged
`all output images are still in use, reusing one` once. It then silently wrote
every frame into a held buffer.

Measurements in hidden 4-minute runs (`kwin_wayland --virtual`) with the GPU
shared with other agents:

- About 400 reuses.
- Every image showed `fb 1`, i.e. held by KWin. None were held by gamescope
  itself.
- With `gamescope_wayland_explicit_sync=false`, no spare was ever needed. With
  implicit sync KWin releases earlier, or claims to.

Release points were also collected only in `Present()`, one composite after
the image had been chosen.

0009:

- `IBackend::WaitForBufferRelease(timeout)` collects host releases. With a
  timeout it waits on all pending explicit-sync release points
  (`drmSyncobjTimelineWait`, `WAIT_FOR_SUBMIT`). The Wayland backend
  implements it, the deferred backend forwards it, and every other backend
  treats it as a no-op.
- `vulkan_avoid_busy_output_image()` works in this order:
  1. Collect releases.
  2. Use a free image or a free spare.
  3. Add a spare (at most 4).
  4. On nested backends, wait up to `refrakt_output_release_wait_ms` (8) for a
     release.
  5. Drop the frame (`refrakt_output_busy_drop` = 1). `vulkan_composite()`
     returns nullopt and the Wayland connector's `Present()` returns -EBUSY
     without logging an error. The host isn't showing new frames meanwhile.
     `refrakt_output_busy_drop=0` reuses an image as before. DRM keeps the
     stock reuse.
- Waits, drops and reuses are logged on the 1st occurrence and every 100th,
  with each image's gamescope and host reference counts.

Proof: hidden `kwin_wayland --virtual` 1920x1080, `--backend wayland -f
--force-composition`, vkcube, muted. KWin was stalled with SIGSTOP for 400 ms
every ~5 s, and screenshots were taken every 30 s.

| Build / setting | Duration | Stalls | Result |
|---|---|---|---|
| 0009, `busy_drop=0` (old behaviour) | 90 s | 16 | 302+ reuses of held images |
| 0009, `busy_drop=1` | 90 s | 17 | 0 reuses, ~300 frames dropped |
| final build, hook on, `refrakt_output_gbm=1` | 3 min | 33 | 0 `reusing` lines, ~500 frames dropped, 1 wait that found a release; screenshots fine (apart from effect-chain ghosting, see below) |

No Xid in any run.

The screenshots with the hook show ghosting of the spinning cube. The installed
0001–0008 binary shows the same ghosting, so it comes from the user's temporal
effects (chain includes dlss5 and CRCGI; vkcube has no motion vectors), not
from 0009.

Test build (0001–0009): `~/.cache/refrakt/scanout-fix3/build/src/gamescope`.
It is not installed.

<!-- SPDX-License-Identifier: MIT-0 -->
# `dlss5`: DLSS Neural Rendering as a refrakt Neural-stage effect

`dlss5` runs NVIDIA's DLSS Neural Rendering model ("DLSS5", NGX feature
`nvngx_dlssnr.dll`) on refrakt's frame by talking to the **external
`dlssnr-helper`** that the user installs and runs themselves (the DLSS5VKLayer
project: a Windows NGX helper under Wine/Proton, fed over shared memory, with
user-supplied NVIDIA DLLs). refrakt only implements the client side of the
helper's shared-memory protocol.

```ini
[general]
chain = dlss5, taa, sharpen     ; auto order puts dlss5 (Neural) before Temporal/FinalLook

[effect.dlss5]
style = 2          ; preset: 0 Native, 1 Natural, 2 Cinematic
intensity = 1      ; 0..1 (the model saturates at 1)
tone = 1           ; local tone 0..4
structure = 1      ; local structure 0..4
skin = -1          ; skin structure, -1 = follow structure
sharpness = 0      ; 0..1
passes = 1         ; multipass 1..5
motion = 1         ; helper's synthetic motion vectors (NV optical flow)
motion_quality = 1 ; 0 fast, 1 balanced, 2 quality
mix = 1            ; refrakt side: how much of the model's edit is applied
ghost_guard = 0.5  ; refrakt side: neighbourhood bound for stale edits (4 = off)
send_every = 1     ; send one frame out of N to the helper
max_age_ms = 500   ; refrakt side: an answer older than this (since its frame) is not shown
helper = 0         ; 0 auto, 1 refrakt (refrakt-ngx-helper), 2 external dlssnr-helper; auto = external for now
```

The same parameters are in `effects.json` (so `refrakt-panel` shows them when
`dlss5` is selected). The helper's stabilizer and denoiser are **not** exposed
and are forced off whenever refrakt writes settings: they, not DLSS5, caused the
bloom seen with the add-on.

## What the user does

1. Install and set up DLSS5VKLayer's helper as its README says (runner,
   `dlssnr-helper import-binaries` for the NVIDIA DLLs).
2. Add `dlss5` to the chain (panel or `refrakt.ini`), start the game with
   `refrakt run -- <game>` (post mode, gamescope hook or layer) or
   `refrakt inject` (injector mode). refrakt starts the helper by itself
   (below); `dlssnr-helper start` by hand works too.
3. Do not arm the DLSSNR Vulkan layer in the same game at the same time: one
   helper channel serves one client. refrakt notices another client and backs
   off.

## Which helper (`helper`)

refrakt has its own NGX helper (`refrakt-ngx-helper`, docs/ngx-helper.md); it
cannot create the DLSSNR feature yet, so `helper = 0` (auto) uses the external
`dlssnr-helper` described here and `helper = 1` only shows a status line
(pass-through). The want file carries `helper=<backend>`.

## Automatic start and stop

```ini
[dlss5]
auto_start = true   ; default; false = never start/stop the helper
```

Nothing is started from inside a game or gamescope. The parts:

- **The effect** (layer and gamescope hook): while `dlss5` is in a running
  chain (recorded at least once and within the last 2 minutes), each effect
  instance rewrites a request file `want-<pid>-<n>` about once a second, also
  while it waits for a slow first answer (fields: alive = the helper answers,
  helper state, pass-through reason) and deletes it when it leaves the chain
  (hot reload) or the process ends. It reads refraktd's `agent.status` and
  shows one line in stats.json `warnings` (so the panel shows it):
  `DLSS5: starting helper…`, `DLSS5: helper running`,
  `DLSS5: helper failed: <reason>`, or, when refraktd is not running,
  `DLSS5: helper not running and refraktd (which starts it) is not running…`.
- **The agent in refraktd** (`daemon/src/dlss5_agent.cpp`, a thread of the
  always-running user service; `refraktd --no-dlss5-agent` disables it,
  `refraktd --dlss5-agent-only` runs only it): once a second it scans the
  request files (fresh = rewritten within 10 s). A fresh request and no helper
  (the helper's own pid file, `/tmp/dlssnr-$UID/helper.pid`, or a client that
  sees it answer) runs `dlssnr-helper start` in its own systemd user scope
  (`systemd-run --user --scope`, so restarting refraktd does not kill it;
  plain exec if systemd-run is unusable). "helper started (pid N)" marks the
  helper as ours (`owned`, kept across refraktd restarts); "already running"
  means someone else's helper, never stopped by refrakt. A failed start, or
  our helper exiting while wanted, is retried after 10, 20, 40 … 300 s; the
  reason is the start command's error line or the helper log's last error. A
  helper that runs but never answers within 90 s is reported as failed, not
  restarted. With no fresh request for 60 s (`REFRAKT_DLSS5_STOP_DELAY_S`)
  the agent runs `dlssnr-helper stop`, only for a helper it started. When
  refraktd exits it stops its helper only if nobody wants it.
- Files: `$REFRAKT_DLSS5_AGENT_DIR`, else `/tmp/refrakt-$UID/dlss5` (0700,
  owned by the user; /tmp because pressure-vessel gives Steam games a private
  `$XDG_RUNTIME_DIR`), format in `daemon/include/dlss5_agent_proto.h`.
  `refrakt dlss5 status [--json]` includes the agent state (`auto`).
- Helper lookup: `$REFRAKT_DLSS5_HELPER`, `dlssnr-helper` on `PATH`,
  `~/.local/bin/dlssnr-helper`. refrakt only calls its `start`, `stop` and
  `config` commands; it never changes the helper or its configuration.

Channel path: `$REFRAKT_DLSS5_SHM`, else `$DLSSNR_SHM`, else
`/tmp/dlssnr-$DLSSNR_UID-or-uid/shm.bin` (the helper's default).

Why the 2-minute grace (bug of 2026-12-11/13): the request used to be
deleted 3 s after the chain last ran the effect. In the gamescope hook the
chain runs only when gamescope composites, and gamescope composites nothing
while its window is hidden (e.g. behind refrakt-panel while you switch
`dlss5` on), in menus or loading screens of some games. refraktd then saw no
request, said "helper running (unused; stops after 60 s)" a few seconds after
starting the helper and stopped it, so the user had to start it by hand. The
journal of 2026-12-11 shows exactly that twice (18:09 and 21:44, GMod in the
gamescope hook); a hidden repro (mpv paused for 20 s inside gamescope) shows
it with the old code and not with the new one.

## Fail-open

refrakt never creates or re-initialises the channel. No file, a file not owned
by the user, a header with a different magic/version (only protocol v19 is
spoken), a helper that is not `Running` or whose heartbeat stopped, a timeout,
a failed answer or an answer older than 1 s: the effect records nothing and the
frame passes through unchanged. The helper is retried every 2 s.

## How a frame flows (no stall in the present path)

The helper round trip (upload, model, readback, Wine) takes milliseconds to
tens of milliseconds, far more than a present can wait. The effect is
therefore asynchronous, with one request in flight:

1. frame W: a compute pass packs the clean frame (before our edit) into a
   host-visible RGBA8 buffer (display-referred; HDR working space is converted
   to paper-white-relative sRGB and clipped to 1).
2. Once the chain's in-flight bound guarantees frame W finished
   (`frameIndex > W + framesInFlight`), a worker thread copies the proxy into the
   helper's shared memory, bumps `seq_req`, waits for `seq_resp`/`seq_ok`, and
   writes answer + sent proxy into a free host-visible upload slot.
3. The next frame copies that slot once to a device-local buffer. While the
   answer is young, `dlss5_compose.comp` adds the **edit** (answer minus the
   proxy it was computed from) to the **current** frame, only where the
   current frame still matches that proxy (below), then bounds the result by
   the current pixel's 3x3 luminance range widened by `ghost_guard`.

### Frame pairing (fix of 2026-12-13, "previous frame stuck on screen")

The answer always belongs to an older frame W than the frame N being shown:
the readback waits `framesInFlight + 1` frames and the helper takes its round
trip, so at 60 fps N - W is typically 7-15 frames (measured: 130-190 ms from
packing W to the answer being taken, with a 30-40 ms helper round trip).
Before the fix the edit of W was added to every frame for up to 1 s, bounded
only by a luminance clamp (±50% of the local range): during any camera or
object motion the edit of W, which contains W's edges and the model's
relighting of W's content, was drawn at W's positions over frame N. That is
the reported "second copy stuck on screen" (captures in
`$REFRAKT_QA_DIR/dlss5/2026-12-13-ghost-before-*.png`: a translucent
copy of an orange barrier and of a walking NPC from about 10 frames earlier).
It was not an SHM sequence bug: `seq_req`/`seq_resp`/`seq_ok`/answered size
were already checked; the pairing was missing in time, not on the wire.

Now (`EditPairing` in `dlss5_logic.h`, unit tested):

- every proxy carries its frame id; an answer is taken only for the proxy
  this instance submitted last and never applied to its own or an earlier
  frame;
- an answer whose frame was packed more than `max_age_ms` ago (default
  500 ms) is not shown at all (pass-through);
- **per pixel**, the edit is applied only where frame N still shows what
  frame W showed: the max over the 3x3 neighbourhood of |N - proxy W| (max
  channel) must be below 3/255 for the full edit, fading to none at 12/255.
  Moved content passes through untouched. This is the "never composite an
  output of another frame" rule at pixel level, which is the only exact form
  of it here: the helper cannot answer within the frame, and its protocol has
  no client motion vectors to reproject the edit with (see below), so the
  edit is never warped;
- a scene cut (analysis provider) or a resize drops the held edit and refuses
  answers to proxies packed before it; a camera jump (more than half of the
  edited pixels stale, counted on the GPU and read back) drops the held edit
  but keeps the answer in flight (the gate judges it, and when the camera
  stops it is the right one).

Trade-off (deliberate, fail-open): while the camera moves, moving pixels show
the game's own image, not DLSS5's; when it stops, the edit comes back with
the next answer (~8 frames at 60 fps). The helper's own temporal history is
reset by the helper itself (its optical-flow scene-cut detection); v19 has no
client-side reset field. A future helper revision with client motion vectors
would allow reprojecting the edit instead of dropping it.

Instrumentation: every 5 s the layer log has a line
`dlss5: pairing 5.0 s: S sent, A answered (R refused), latency avg … ms / … frames;
C of F frames composited (edit age avg/max …), pass-through: … no answer,
… too old, … after reset; … resets, … camera jumps; stale px blocked …% of … edited`.
With `REFRAKT_LOG_LEVEL=debug` each frame logs the ids: answer for frame W
returned at frame N, "composite edit of frame W (age k)" or "pass-through
(reason)", and the GPU counts (edited / stale pixels) per composited frame.

Cost in refrakt's frame: one pack pass on send frames, one image copy plus one
compose pass per frame with a young answer; CPU copies run on the worker
thread.

## Motion vectors and depth: what the protocol allows

Confirmed by reading the full v19 header (`common/shm_protocol.h`, 2072 bytes
with the stabilizer fields appended after the 2056 bytes of v19 proper) and the
helper's `main.cpp`:

- **Motion** flows only helper -> client (`wantMotion`/`motionSeq` and the
  third region, for the DLSSNR layer's pipelined reprojection). There is no
  field or region for a client to send motion vectors. The helper always binds
  its own synthetic motion field (NV optical flow between consecutive proxies,
  deadzone-filtered on the GPU) or zeros. refrakt therefore uses the helper's
  synthetic MV (`motion`, `motion_quality` params) and **cannot pass its own
  motion provider's vectors**. Limitation, documented, accepted for now.
- **Depth** is not in `shm.bin` either, but the helper has a separate,
  opt-in input: `depth.bin` next to `shm.bin` (`common/depth_protocol.h`,
  magic `DPT1`, written by the helper project's `dlssnr-depthd.py`): a seqlocked
  header plus a relative inverse depth map (float32, model resolution, at most
  1M texels) and box-filtered guide colours, tagged with the `seq_req` of the
  frame it belongs to. The helper upsamples it and binds it as `DLSSNR.Depth`.
  refrakt does not write it yet; its own depth (refraktd, Depth Anything V2
  relative inverse depth) has the same shape, so a refrakt-side `depth.bin`
  writer is a possible follow-up that needs no helper change.

Future option (the user's own repo, not refrakt): a new helper protocol
revision with a client -> helper motion region (and depth in `shm.bin`) would
let refrakt hand over its engine/provider motion and depth. refrakt would then
add that revision next to v19.

## Licence boundary

- refrakt is MIT-0. The DLSS5VKLayer project contains GPL-3.0 code
  (OptiScaler and the DLSSNR forks). **No code of it was copied into refrakt.**
  `effects/dlss5/src/nr_wire.h` lists only the byte offsets and values of the
  fields refrakt reads or writes, an interface needed to interoperate; the
  client (`nr_client.cpp`), the async exchange, both shaders and the
  composition are refrakt's own.
- refrakt's composition (edit = answer - proxy, added to the current frame
  under a neighbourhood clamp) is a generic residual + TAA-style clamp, not the
  RenoDX composition. RenoDX (MIT) is therefore not used and nothing is placed
  in `effects/third_party`; if its composition is wanted later, it may be added
  there with its MIT licence text and attribution.
- No NVIDIA binary or header is used, built or shipped by `dlss5`. The NGX DLLs
  stay in the user's helper setup (bring-your-own).
- The helper runs as its own process; refrakt links nothing from it.

## Testing notes

`meson test dlss5_logic` covers parameters, slot bookkeeping, the channel
path and the client against a fake helper on a sparse temp file (attach
refusals, settings write incl. stabilizer off, round trip, timeout, other
client detection). GPU tests run only in a hidden `kwin_wayland --virtual`,
muted, against a scratch copy of the helper setup (never the user's
`~/.local/share/dlssnr`, config or prefix).

Results 2026-12-09 (RTX 5060 Ti, installed helper v19 under GE-Proton11-11 in
a scratch HOME/prefix, vkcube, `chain = dlss5`, Cinematic, 1 pass):

| path | resolution | answers | helper round trip | dlss5 GPU | fps |
|---|---|---|---|---|---|
| `refrakt run` (gamescope hook) | 960x540 | ~8/s | 15-20 ms | 0.026 ms | 60 |
| `refrakt run --no-gs-hook` (layer in gamescope) | 1280x720 | ~8/s | 17-27 ms | 0.05 ms | 60 |
| `refrakt run --no-gamescope` (injector) | 960x540 | ~4/s | 70-80 ms | - | - |
| no helper (fail-open) | 960x540 | - | - | 0.000 ms | 60 |

First answer about 4 s after start (model load). Stopping the helper mid-run:
"helper not running (state 5); pass-through" within one timeout, the game kept
presenting, the stale edit was dropped after 1 s, and refrakt kept retrying
quietly. Answers arrive every ~4 frames at 60 Hz because the readback is
handed over only after the in-flight bound (`framesInFlight + 1` frames); the
mean edit on vkcube is ~2/255 (the model has no faces or materials to work on
there, so this proves the plumbing, not the look).

Hidden repro 2026-12-13 (kwin --virtual, muted mpv, a 1280x720 pan over a
Cyberpunk 2077 frame, scratch helper, Cinematic, 1 pass; scripts in
`~/.cache/refrakt/dlss5ghost-test/`): helper round trip 30-40 ms, ~7 answers/s
at 60 fps, mean model edit ~9.5/255. Before: every frame composited with an
edit 8-15 frames old, during pans the edit's high-frequency part on flat
source areas rose from 1.0 to 1.5-1.8/255 (the visible copy). After: 0
refused answers, 33-50% of edited pixels blocked as stale during the pan
segments, pans show 0-1/255 residual edit (moved pixels pass through), still
frames keep the full edit (8-10.5/255). Same results through the gamescope
hook; no Xid. Auto-start: with mpv paused 20 s the old effect deleted its
request (agent: "unused; stops after 60 s"), the new one kept it (layer and
gamescope hook).

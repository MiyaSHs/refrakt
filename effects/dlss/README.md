<!-- SPDX-License-Identifier: MIT-0 -->
# dlss_dlaa (experimental)

Runs the NVIDIA driver's built-in DLSS on the composited frame as DLAA
(render res = output res, jitter 0). Stage `Temporal`, effect name `dlss_dlaa`.

- The driver's NGX core `libnvidia-ngx.so.1` is `dlopen`ed at runtime, never linked.
- Build with `-Ddlss=enabled` (default disabled). Configure fetches the public
  NVIDIA DLSS SDK headers (NVIDIA RTX SDKs licence, **not** MIT-0) into
  `<builddir>/effects/dlss/ngx_sdk_include`. They are never committed or installed.
  Pin: `-Ddlss_sdk_ref=<git ref>`.
- Default builds (dlss disabled) leave `dlss_dlaa` out of the build dir's
  `effects.json` (`shaders/effects/filter_effects_json.py`), which `refrakt
  install` installs, so the panel does not offer it. No shipped preset uses it.
  It is never in the gamescope hook (post mode): it needs NGX device extensions
  gamescope's device does not enable. A chain that still names it logs
  "unknown effect dlss_dlaa (not available in this build; dropped)".
- Feature used: Ray Reconstruction (`dlssd`, `libnvidia-ngx-builtin-dlssd.so`,
  shipped with the driver). Super Sampling needs a Linux DLSS-SR snippet the
  driver does not ship (capability query: `SuperSampling.Available=0`,
  `FeatureNotFound`); `feature = 1` selects it if one is present.
- Inputs: colour (working RGBA16F copy), `motion` provider (px current->previous,
  MV scale +1 = NGX's convention (MV = previous - current position, px, without
  jitter; confirmed in GMod with engine-reproject motion: `mv_invert = 1` raises
  motion-compensated instability 1.36 -> 2.03 and disocclusion ghosting 4.2 -> 5.9), `mv_invert`/`mv_scale`
  params for experiments; blitted + rescaled if not at full res), `depth` provider (inverse depth, `DepthInverted` + HW
  depth) or a flat 0.5 dummy, and the RR guides below. Scene cut -> reset.
- **RR guides** (`normals`, `matrices`, `fov`, `depth_ratio`, `sky_cutoff`
  params): view-space normals reconstructed from the depth provider each frame
  (`shaders/dlss_normals.comp`, refrakt_gtao's XeGTAO edge-aware helper
  `effects/screenspace/shaders/ss_normals.glsl`), unpacked [-1, 1] in RGBA16F,
  facing the camera; an identity `WorldToViewMatrix` (the normals are view
  space) and a perspective `ViewToClipMatrix` for the assumed vertical FOV
  (`fov`, default 70) that matches refrakt's depth: left-handed (x right, y up,
  z forward), near 1, far `depth_ratio`, reversed Z, so the inverse depth
  handed to NGX is exactly that projection's depth. Layout: D3D / DLSS SDK
  convention, row vectors (clip = v * M), row-major (`dlss_logic.h`, unit
  tested). No depth yet -> flat normals facing the camera (0,0,-1).
  `normals = 0` + `matrices = 0` is the old behaviour (flat (0,0,1), no
  matrices).
- **dlssd needs a normals guide**: with no normals the output is black
  (evaluate still returns Success). Normals alone are enough; albedo/roughness
  are optional.
- Device extensions NGX needs (`VK_NVX_binary_import`, `VK_NVX_image_view_handle`,
  `VK_KHR_buffer_device_address`, `VK_KHR_push_descriptor`) are added at
  `vkCreateDevice` only if the config chain contains `dlss_dlaa` or
  `REFRAKT_DLSS=1` (`REFRAKT_DLSS=0` forces off). Adding the effect later needs
  a gamescope restart.
- NGX init: the driver core accepts the `NVSDK_NGX_VULKAN_Init_Ext2` signature
  documented in `nvsdk_ngx_vk.h` (snippet branch). The public `Init` signature
  returns `OutOfDate`. `REFRAKT_NGX_INIT=init|ext2|auto` to experiment.
  `NVSDK_NGX_VULKAN_Shutdown1` crashes on the core (device or nullptr); the
  deprecated no-argument `NVSDK_NGX_VULKAN_Shutdown()` works and is called when
  the last NGX device is destroyed, so a recreated device can init NGX again
  (without it the second init segfaults; `refrakt-ngx-probe --cycles 3 --shutdown old`).
  `REFRAKT_NGX_SHUTDOWN=0` skips it (keep-alive; no re-init then).
- Bring your own: `$REFRAKT_NGX_DIR`, else `~/.local/share/refrakt/ngx/`:
  a `libnvidia-ngx.so.1` there is preferred over the driver's. Feature search
  paths are only passed on the `init` route (the ext2 route has no
  FeatureCommonInfo), so BYO snippets next to it are untested.
- User model files: `$REFRAKT_NGX_MODEL_DIR`, else `<BYO dir>/models` if it
  exists. The core reads its models directory from a JSON config
  (`$__NGX_CONF_FILE`, key `ngx_models_path`, default
  `/usr/share/nvidia/nvidia-ngx-conf.json`); refrakt writes
  `$XDG_RUNTIME_DIR/refrakt/ngx/nvidia-ngx-conf.json` and sets `__NGX_CONF_FILE`
  before init (an existing `__NGX_CONF_FILE` wins). NGX creates `models/` inside
  it; loading a real user snippet from there is untested.
- Logs/temp: `$XDG_RUNTIME_DIR/refrakt/ngx`; `REFRAKT_NGX_LOG=1` for verbose.

## Injector mode (Proton / Wine games)

- The layer used must be built with `-Ddlss=enabled` (the GMod capture layer in
  `~/.cache/refrakt/gmod-layer` is not). A chain that names only effects missing
  from the build used to pass frames through silently; it now logs
  `chain: (empty)` + `unknown effect dlss_dlaa (not available in this build; dropped)`.
- Under Wine the layer runs on Wine's small Unix-side stack, and
  `NVSDK_NGX_VULKAN_Init_Ext2` crashed GMod there (game gone, no log line, no
  Xid). Every NGX core call now runs on one worker thread with a 64 MiB stack
  while the calling thread waits (`ngxCall`, `ngx_runtime.h`), which fixes it;
  `REFRAKT_NGX_THREAD=0` calls inline again.
- `REFRAKT_DLSS=1` enables the NGX device extensions even when the chain at
  `vkCreateDevice` does not name `dlss_dlaa` (needed to switch to it later).
- Engine jitter (`[provider.motion] engine_jitter = on`): `FrameContext::jitter`
  (pixel p shows the unjittered image at p - j) goes to NGX `Jitter_Offset_X/Y`
  times the `jitter_sign` param (default +1; `REFRAKT_DLSS_JITTER_SIGN=+1|-1`
  overrides it). See docs/motion-results.md "DLAA in Source" for the sign test.
- History reset: on feature (re)creation and on `scene_cut` (now an optional
  need, so the provider runs with the chain).

## Probe

`build/effects/dlss/refrakt-ngx-probe [--guides [asnr]] [--feature rr|ss]
[--size WxH] [--frames N] [--depth16]` — offscreen (no window): loads NGX,
creates a device, creates the feature, evaluates N frames on flat images and
reads back the centre pixel.
`--feature lw` asks the core about Reflex 2 Frame Warp (NGX feature 15,
`Latewarp.*` capabilities) and tries to create it: on driver 620.85.02 the Linux
core has no latewarp snippet (FeatureNotFound; docs/framewarp.md "Vulkan route").

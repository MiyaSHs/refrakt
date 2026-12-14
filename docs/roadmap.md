<!-- SPDX-License-Identifier: MIT-0 -->
# Roadmap

## Where things stand

The original milestones are all in place in some form:
- **M1** layer in nested gamescope, effect chain with auto order, CLI, latency
  measurement, gamescope soft-fork patches;
- **M2** panel, ReShade `.fx` (compiler, preset import, curated packs), A/B split;
- **M3** motion (NVIDIA optical flow + compute fallback), HUD mask, scene cut,
  TAA / accumulation, FPS limiter, low-latency sleep, Smooth Motion toggle;
- **M4** refraktd depth runner (ONNX Runtime / TensorRT) and depth effects
  (AO, GTAO, SSGI, SSR, fog, DoF), temporal depth filter, edge snapping;
- **M5** Inject mode with the training-data recorder, dataset and training
  tooling, refrakt's own depth models;
- **M6** mouse late-warp, DLSS DLAA experiment, DLSS5-style helper add-on,
  Reflex 2 Frame Warp under Proton (experimental).

What follows is what is still open, roughly by area.

## Stability and correctness

- Inject mode: pick the main-view depth pass robustly on Source maps where a
  depthless pass (3D skybox) comes last.
- Layer validation errors in Vulkan 1.0 applications (features2/properties2
  calls, RGBA8 storage textures).
- Engine camera scan cost (~1 ms/frame CPU) in Inject mode.
- TF2 / native Source camera one frame off on moving frames.
- gamescope crashes on SIGINT inside the NVIDIA shader compiler (upstream).
- NVIDIA optical-flow re-probe in-process (off by default).
- Film / Photoreal / Bodycam lose their `.fx`-based look where only a
  compute queue is available; decide how those presets behave there.
- gamescope patches on real DRM KWin, high refresh and VRR; frame-lead default.
- Tearing on the gamescope Wayland backend.

## Depth

- Promote the newest depth model and switch the default.
- Merged synthetic data generator (random character count, map or plain
  backgrounds, several shots per scene).
- Temporal-consistency regulariser to reduce pan wobble; recurrent / video
  depth model only if wobble ever becomes visible.
- Depth rate tied to shown frames, with a GPU budget cap.
- Edge-snap and AO halo follow-ups; 4K timings on an idle GPU.
- "Edge dip" metric in evaluation; bound the training cache's disk use.
- HQ (non-realtime) depth base for parallax use; check third-party weight
  licences before any release of HQ weights.
- Clean Inject-mode training frames without HUD (pre-UI frame in ingest).

## Effects

- SSR: 4K timing on a quiet GPU, motion / HUD-mask check on moving clips.
- AO with motion by default in quality presets (cost vs. stability).
- Combined AO + SSGI effect, then a preset recheck.
- HUD mask: translucent panels and minimap discs in Overlay mode.
- Inject mode: pre-UI colour per game, pre-tonemap (HDR) colour grab, real
  G-buffer normals for UE4/5 and REDengine feeding AO / SSGI / SSR, Source
  light constants as a light list.
- Material provider (normals, roughness, metalness, albedo) and, later, a
  screen-space material model trained on real G-buffers.
- Own frame generation, only if it beats NVIDIA Smooth Motion.
- Texture fidelity options (forced anisotropic filtering / LOD bias).

## Latency and upscaling

- Inject mode: gate on present completion (`VK_KHR_present_wait`) when
  vsync-bound.
- GPU-bound Overlay-mode latency with more rounds.
- Live check of SGSR upscaling through the hook; temporal in-hook upscaler
  only if a jittered input ever exists; a small depth-guided AI upscaler only
  if it clearly beats SGSR.
- Late-warp: cursor-visible flag from gamescope, validation in real games.

## Engines and platforms

- Engine profiles (REDengine, Source, UE4/5): SPIR-V shader replacement for a
  pre-tonemap grab and HUD split; projection jitter injection for real
  TAA / DLAA with engine motion vectors.
- 32-bit layer build for 32-bit OpenGL Source / GoldSrc games under Zink.
- Native Source games on ToGL OpenGL vs. Vulkan detection; Zink performance.
- Frame Warp: proof in real gameplay, Unreal Engine support, DLSS Frame
  Generation through the same NGX route.
- Packaging: Arch installer and PKGBUILD.

## Ideas, not scheduled

- VR "3D screen" from depth (DIBR) via OpenXR.
- HDR-aware depth model trained on real HDR buffers.

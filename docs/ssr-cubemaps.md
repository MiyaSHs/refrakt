<!-- SPDX-License-Identifier: MIT-0 -->
# SSR vs baked cubemaps (research, 2026-12-14)

Question: in injector mode, can refrakt replace or suppress a game's own cubemap
reflections so `refrakt_ssr` (docs/ssr.md) does not stack on top of them, and
what is generic vs per-engine? Status: research plus one cheap offline check
(Source BSP cubemaps, below). No in-game prototype: it needs a game instance
plus new layer hooks, and the measurements below already show where the work is.

## What the post effect does today (generic, every mode)

`refrakt_ssr` works on the final colour. Without material data it reflects only
where the heuristic allows (flat, up-facing, smooth-looking surfaces). A miss
falls back to the pixel's own colour, so the picture stays as the game drew it,
including the game's cubemap reflection on that pixel. With a cubemap present
the result is therefore cubemap + a bit of SSR, mixed by Fresnel. This is safe,
because nothing ever disappears, but it double-counts where both reflect. That
is the reason `strength` and `f0` are conservative by default.

## Source engine (TF2, GMod, HL2; DXVK D3D9)

- Materials: `$envmap env_cubemap` on LightmappedGeneric / VertexLitGeneric
  (+ `$envmaptint`, `$envmapmask`, `$basealphaenvmapmask`, `$normalmapalphaenvmapmask`).
  `env_cubemap` resolves per object to the nearest `env_cubemap` entity, which
  `buildcubemaps` baked into the BSP pakfile.
- **Offline check (done):** BSP lump 40 is a zip.
  - ctf_2fort.bsp: 4861 pak entries, of which 174 are `materials/maps/ctf_2fort/c<x>_<y>_<z>[.hdr].vtf`.
  - gm_construct.bsp: 56 such files.
  - The first ones are 16x16 / 32x32, VTF flags 0x600c (ENVMAP set), format 24 = RGBA16161616F (HDR).
  - So these are small, static, per-map cube textures, uploaded once at map load
    (script: scratchpad, `bspcube.py`; reads the BSP read-only).
- **How they reach Vulkan:**
  - DXVK creates every D3D9 cube texture as a VkImage with `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT`, 6 layers,
    and samples it through a `VK_IMAGE_VIEW_TYPE_CUBE` view.
  - The injector already hooks `CreateImage`, `CreateImageView`, `UpdateDescriptorSets(WithTemplate)` and
    `CmdBindDescriptorSets` (docs/injector.md, used for the camera read).
  - Tagging "colour-format cube views" therefore costs a set lookup per descriptor write.
  - Filters:
    - colour formats only, which drops point-light shadow cubes (depth formats);
    - size ≤ 256 helps further (`env_cubemap` faces are 16–256 px).
  - The Source skybox is six 2D textures, not a cube.
- **Options:**
  1. **Cvar, no layer work.** `mat_specular 0` turns envmap specular off in
     single-player GMod / HL2. TF2 may flag it as a cheat: verify per game. This
     cleanly removes the cubemap term, and `refrakt_ssr` then supplies all
     reflections. Cost: misses become non-reflective (matte), which is
     honest but loses shine on surfaces SSR cannot see (off-screen, sky).
  2. **Blank the cubes in the layer.**
     - `CmdClearColorImage` (black) on tagged cube images after their upload
       copy; the envmap term then multiplies to 0.
     - Same visual result as 1, but works where the cvar is locked.
     - It must re-clear after every new upload (map change).
     - Risk: water / glass / refract shaders that also sample `$envmap` turn black-ish.
  3. **Blank + use the cube as SSSR's fallback.** Copy each cube before blanking.
     - SSSR's original miss path (`SampleEnvironmentMap`, replaced by refrakt's pixel-colour fallback,
       third_party/fidelityfx-sssr README.refrakt change 3) can sample it again.
     - Which cube a pixel used is per draw, not per pixel. We only know it for the
       draws that bound it; per-pixel attribution would need an ID buffer written
       by our own pass during the game's draws (not possible post-hoc).
     - The practical variant uses the most-bound cube of the frame. That is wrong
       in mixed scenes: the "mismatched fallback" risk.
  4. **Blend (keep cubes, tone them down).** Scale the cube contents (for example ×0.5)
     instead of clearing, and let SSR add the rest. This is the least wrong on misses,
     but the cubemap part is not view-correct anyway.
- **Recommendation for Source:** 1 where the cvar works, else 4 (×0.3–0.5).
  Both are cheap, and 4 never produces black holes. 3 is only worth it if a
  per-draw cube → per-pixel mask becomes available (an injector feature of its own).

## Unreal Engine 4 / 5

- **Reflection captures:**
  - `SphereReflectionCapture` / `BoxReflectionCapture` are pre-filtered into
    one `TextureCubeArray`.
  - They are applied in the deferred reflection-environment pass (compute or full-screen pixel shader,
    after the lighting pass), mixed with SSR (`r.SSR.Quality`, 0 = off) and the sky light.
  - UE5 normally uses Lumen reflections instead (`r.Lumen.Reflections.Allow`).
- **Suppression is per-game config:**
  - The cvars go in `Engine.ini` `[SystemSettings]`: `r.ReflectionEnvironment=0`, `r.SSR.Quality=0`.
  - Shipped games often ignore or lock them, so check per game.
  - In the layer, a cube array image (`CUBE_COMPATIBLE`, 6·N layers, mipped) is easy to spot.
  - Blanking it is the same trick as Source option 2, and has the same risks.
- **The real win is the G-buffer.**
  - UE4.26+ / UE5 deferred: GBufferA = world normal (octahedral / 10-10-10-2), GBufferB = metallic,
    specular, roughness, shading model ID (RGBA8).
  - They are written by the base pass with 4–6 colour attachments of the swapchain size.
  - An injector capture of GBufferA/B gives `refrakt_ssr` exactly what it lacks: the optional
    `normals` and `material` providers. `ssr_prep` already prefers them when bound.
    Layout differences between versions (encoding of the normal, channel order) are per-engine work.
  - A game that already has SSR + captures gains little from ours. The case for
    `refrakt_ssr` in UE is games with SSR off or with bad SSR.

## Cyberpunk 2077 (REDengine 4, vkd3d-proton)

- It has its own SSR (Settings → Graphics → Screen Space Reflections Quality: Off … Psycho),
  RT reflections, and local environment probes as the fallback.
- The QA frames (`$REFRAKT_QA_DIR/ssr/cp-*`) show the game's reflections already in the
  picture. `refrakt_ssr` adds little and double-counts. **Recommendation:** keep it off for
  Cyberpunk.
- Turning the game's SSR off to use ours instead is worse: our reflectivity is a heuristic,
  while the game has real roughness from its G-buffer.
- Cube/probe suppression in a D3D12 title means tagging cube SRVs through vkd3d-proton's
  descriptor heaps. That is possible with the same hooks (heap writes become descriptor
  buffer / set writes), but it is not worth it here.

## Generic vs per-engine

| Piece | Generic | Per-engine |
|---|---|---|
| Post-mode SSR on final colour + heuristic + pixel fallback | yes (shipped) | strength / f0 defaults per game profile |
| Detecting cube texture binds (image flags, view type, descriptor writes) | yes, Vulkan-level (DXVK, vkd3d, native) | which cubes are reflections (size and format filters; UE cube arrays) |
| Blanking / dimming cube contents | yes (clear / scale after upload) | which shaders also use them (water, glass) |
| Disabling via cvar / ini | no | Source `mat_specular`, UE `r.ReflectionEnvironment`, game menus |
| Material data (roughness, metallic, normals) | no | G-buffer layout per engine / version |

## Risks

- **Mismatched fallback on misses:** with cubes blanked, a missing ray has nothing
  to show. Matte with option 1/2; option 3 shows the wrong cube. The pixel-colour
  fallback (today) never mismatches, but it double-counts.
- **Off-screen objects** are never reflected (screen-space limit). Blanking cubes
  turns "approximately right" into "absent" for everything behind the camera or
  above the screen top, which is most ceiling/sky reflections on floors.
- **Disocclusion and silhouettes:** AI depth smears silhouettes. Hits there are
  suppressed by the silhouette guard (hit confidence), which makes more misses.
- **HUD:** reflected HUD elements, guarded by the HUD mask on both the origin
  (no reflection) and the hit (confidence 0). The static-image QA cannot test it,
  because the mask is temporal.
- **Anti-cheat / multiplayer:** layer changes to game textures are single-player only
  (the project rule); cvars marked cheat need `sv_cheats`.
- **Cost:** tagging is cheap. Copies/clears happen once per upload, not per frame.

# Third-party components

All third-party code lives in a `third_party/<name>/` directory (top level or
inside the module that uses it, e.g. `fx/third_party/`) together with its licence
file. Only permissive licences are accepted (MIT, BSD, Apache-2.0, Zlib, ...);
GPL/LGPL/AGPL code and vendor binaries are never included.

| Component | Version / commit | Licence | Location | Used for |
|-----------|------------------|---------|----------|----------|
| ReShade FX effect compiler (`source/effect_*`) | crosire/reshade @3d18210, 3 refrakt patches (see README.refrakt) | BSD-3-Clause | `fx/third_party/reshadefx/` | .fx preprocessing, parsing, SPIR-V codegen |
| SPIRV-Headers (`spirv.hpp`, `GLSL.std.450.h`) | KhronosGroup/SPIRV-Headers @7845730 | MIT-style (Khronos) | `fx/third_party/spirv-headers/` | SPIR-V enums for the ReShade codegen |
| stb_image (`stb_image.h`) | nothings/stb v2.34, unmodified | MIT (or public domain, Unlicense) | `fx/third_party/stb/` | decoding image-file textures of .fx effects |
| ONNX Runtime C API headers | 1.32.0, unmodified | MIT | `daemon/third_party/onnxruntime/` | refraktd; the library itself is dlopen'ed at runtime, not shipped |
| AMD FidelityFX FSR2 GPU shaders (`gpu/ffx_*.h`, `gpu/fsr2/*.h`, `gpu/spd/ffx_spd.h`, 5 Vulkan `ffx_fsr2_*_pass.glsl`) | FidelityFX-SDK v1.1.4, one local change (prepared-input image format, see README.refrakt) | MIT | `effects/accum/third_party/fidelityfx/` | `accumulate` temporal effect (compiled to SPIR-V at build time) |
| AMD FidelityFX SSSR 1.5 + reflections denoiser (`gpu/sssr/*.h`, `gpu/denoiser/ffx_denoiser_reflections_*.h`, `gpu/spd/ffx_spd.h`, 8 Vulkan pass `.glsl`, blue-noise sampler tables `.cpp`) | FidelityFX-SDK v1.1.4 @c6efa6b, local changes listed in README.refrakt (pixel-colour fallback, hit confidence, motion-vector reprojection, storage formats) | MIT | `effects/screenspace/third_party/fidelityfx-sssr/` | `refrakt_ssr` screen-space reflections (compiled to SPIR-V at build time; core `ffx_core*.h` shared with the FSR2 copy above) |
| Intel XeGTAO (`XeGTAO.hlsli`, `XeGTAO.h`, `vaGTAO.hlsl`), GLSL port | GameTechDev/XeGTAO @a5b1686 (see README.refrakt for the changes) | MIT | `effects/screenspace/third_party/xegtao/` | `refrakt_gtao` ambient occlusion (compiled to SPIR-V at build time) |
| gamescope patch context (`patches/gamescope/*.patch`) | ValveSoftware/gamescope, newest release tag at `refrakt gamescope update` time (3.17.1) | BSD-2-Clause | `patches/gamescope/` | soft-fork patches; gamescope itself is fetched and built locally, never committed |

## Bundled ReShade shaders (`effects/third_party/`)

Installed to `<datadir>/refrakt/fx-bundled` and used as a default shader root
(chain names `fx:<repo>/...`). Every file's licence is recorded in `REUSE.toml`;
`tools/fx-bundle-update.sh` refreshes them from the upstream commits below.

| Directory | Upstream @commit | Files | Licence |
|---|---|---|---|
| `reshade-core` | crosire/reshade-shaders `slim` @fd00221 | `ReShade.fxh` | CC0-1.0 |
| | | `Deband.fx` (Niklas Haas, haasn), `UIMask.fx` (Lucas Melo) | MIT |
| `reshade-legacy` | crosire/reshade-shaders `legacy` @bcb5ba5 | `AdaptiveSharpen.fx`, `Colourfulness.fx` (bacondither) | BSD-2-Clause |
| | | `MagicBloom.fx` (luluco250) | MIT |
| `sweetfx` | CeeJayDK/SweetFX @93ddf39 | 20 effects + `SMAA.fxh`, SMAA area/search textures, `Layer.png` | MIT (CeeJay.dk; SMAA: Jimenez et al.; CAS: AMD) |
| `prod80` | prod80/prod80-ReShade-Repository @1c2ed5b | all `PD80_*` effects except the LUT packs, `PD80_00_*.fxh`, noise textures | MIT (`PD80_04_Color_Temperature`: MIT AND CC-BY-3.0, colour-temperature code after Renaud Bédard, shadertoy lsSXW1, CC-BY-3.0; also credits Tanner Helland's algorithm) |

Left out on purpose: `CRT.fx` (GPL), FXAA (NVIDIA licence), DPX / Technicolor /
Border / LiftGammaGain / Sepia (authorship and licence not stated in the file),
Ganossa's `AmbientLight.fx` / `FakeMotionBlur.fx` (copying needs the author's
permission), anything from qUINT / iMMERSE (Marty McFly, not redistributable).

## Upstream shaders (fetched at install / on request, never committed)

`refrakt shaders update` downloads these from the author's own GitHub repo into
the user's shader root, keeps their licence file next to them and records the
commit in `.refrakt-source.json`. They are not part of refrakt and are not
redistributed by it.

| Source | Author | Licence | When |
|---|---|---|---|
| CRCGI (FlibbertigibbetLollygagger/CRCGI-Compensated-Radiance-Cascade-SSGI), pinned fallback b9fb6a9 | FlibbertigibbetLollygagger | the author's own custom, honour-based licence (`LICENSE` in the fetched copy) | `refrakt install`, `refrakt shaders update`, daily refresh once installed |
| LumeniteFX (lumenitefx/LumeniteFX), pinned fallback a6d42fc | Afzaal (Kaidō) | AGNYA License rev 1.4: no redistribution except via the author's official links | only `refrakt shaders update lumenitefx` |

## Models and weights (downloaded, never committed)

| Model | Licence | Used for |
|-------|---------|----------|
| Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf`) | Apache-2.0 | refraktd default model (`refrakt-fetch-model`), student initialisation in `ml/` |
| MoGe-3 vitl | MIT | teacher labels in `ml/` (offline only) |
| DA3MONO-LARGE | Apache-2.0 | teacher labels in `ml/` (offline only) |

Non-commercial weights (e.g. CC-BY-NC DA3-LARGE-1.1) are refused by `ml/refrakt_ml/label.py`.

## Synthetic studio (`ml/refrakt_ml/synth/`): runtime dependencies and assets (never committed)

| Component | Licence | Used for |
|-----------|---------|----------|
| moderngl (+ glcontext), pip | MIT | headless OpenGL (EGL) renderer |
| trimesh, pip | MIT | glTF / GLB / VRM loading |
| Poly Haven HDRIs and textures, downloaded at runtime to `~/.cache/refrakt/synth-assets` | CC0 | backdrops (sky domes, floors, walls, plates) |
| Character models (GMod playermodels, user imports) | their authors' terms; local only | rendered into local training data, never redistributed |

The model converter (MDL / PMX / FBX -> posed GLB) uses Blender (GPL) and its add-ons: an external converter
(not included). The repo only reads the resulting glTF files.

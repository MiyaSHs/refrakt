<!-- SPDX-License-Identifier: MIT-0 -->
# ReShade .fx compatibility

Snapshot of 2026-12-09: every repo `refrakt fx fetch all` offers (15 sources,
225 `.fx` files, 249 techniques), compiled headlessly with
`build/fx/refrakt-fx-check <root> --validate --tsv out.tsv` (1920x1080 defines,
SPIR-V target `auto`, every entry point checked by `spirv-val --target-env
vulkan1.0`). Proprietary / unlicensed sets (qUINT, iMMERSE, ZenteonFX, most of
the official `reshade-shaders`) are not fetched or tested; from the official
`slim` and `legacy` branches only files whose header carries a permissive
licence are used (`reshade-core`, `reshade-legacy`).

Re-run:

```
REFRAKT_SHADER_DIR=~/.cache/refrakt/fx-compat/shaders refrakt fx fetch all
build/fx/refrakt-fx-check ~/.cache/refrakt/fx-compat/shaders --validate --tsv out.tsv
tools/fx-gpu-sample.sh -r ~/.cache/refrakt/fx-compat/shaders none fx:<file>:<technique> ...
```

## Real-world presets wave (2026-12-09, evening)

Goal: a ReShade preset someone downloads should work here as is. Sweep set:
the 15 permissive repos plus the official `slim` and `legacy` branches,
qUINT and AstrayFX (bring-your-own, tested locally only, never fetched or
bundled) and CRCGI: 317 techniques. Compile = `refrakt-fx-check --validate`;
GPU = vkcube 1280x720 in a hidden `kwin_wayland --virtual` through the
layer, pass = app alive, effect built (or passed through), no layer errors.
"Before" is the build at the start of this wave, "after" the commit that
adds this section. GPU runs are 3 s each; the after-failures were re-run at
10 s.

| Source | Compile before | Compile after | GPU before | GPU after |
|---|---:|---:|---:|---:|
| acerola, corgifx, daodan, filmic, fxshaders, glamarye, insane, niceguy, prod80, sweetfx, vort, reshade-core, reshade-legacy (permissive, 212) | 212 | 212 | 210 | 212 |
| cshade | 30/31 | 30/31 (+1 passes through) | 27/31 | 31/31 |
| smolbbsoop | 2/6 | 4/6 (+2 HDR-only, pass through in SDR) | 1/6 | 5/6 |
| official `slim` | 5/6 | 6/6 | 5/6 | 6/6 |
| official `legacy` | 29/29 | 29/29 | 29/29 | 29/29 |
| qUINT (BYO) | 7/7 | 7/7 | 7/7 | 7/7 |
| AstrayFX | 13/14 | 13/14 (+1 passes through) | 12/14 | 14/14 |
| CRCGI | 11/12 | 11/12 | 0/12 | 2/12 within 10 s, see below |
| **total** | **309/317** | **312/317** | **291/317** | **306/317** |
| LumeniteFX (BYO / opt-in fetch) | 8/8 | 8/8 | n/a | 8/8 |
| bundled root (`effects/third_party`, with shared textures) | | 57/57 | | 57/57 |

Left: CRCGI's compute build (`Compute Shader/CRCGI_v3.fx`) needs the
author's ReShade add-on (not available to a Vulkan layer; the pixel-shader
build is the one refrakt uses). CRCGI's pixel-shader builds compile in about
a second but the driver needs 20 to 80 s for their 55 pipelines on the first
use (then about 4 s from the pipeline caches), so the 10 s run cut them off;
`CRCGI_v3_PixelShader` was checked to build and run. smolbbsoop's
`CompilationErrorsRGB` is a technique that exists to show a compile error.
GPU failures before were the `#if`'d-out techniques (init failed), a UTF-8
BOM (DisplayDepth), paths with spaces (CRCGI, Volumetric Fog) and slow
builds.

### Fixes in this wave

| Problem | Hit | Fix |
|---|---|---|
| Presets only partly imported: no `TechniqueSorting`, per-file `PreprocessorDefinitions` merged into global ones, ReShade 6 `+` duplicates, `Key*` entries as params | most real presets | `refrakt preset import` / `fx import` rewrite (docs/fx.md) |
| No way to use a game's own shader folders | anything not fetched by refrakt | `[fx] search_paths` / `texture_paths` (ReShade.ini `EffectSearchPaths` / `TextureSearchPaths`, imported), several shader roots, cross-root includes |
| Depth texture assumed the default `RESHADE_DEPTH_*` | DisplayDepth, MXAO, RTGI-style effects with custom defines | the helper encodes depth for the effect's own defines (inverse of `GetLinearizedDepth`); all macros predefined |
| `BUFFER_COLOR_SPACE` always 1 | HDR-aware effects | 2 (scRGB) in the HDR working space, recompile on change |
| `timer` wrapped, `random` / `pingpong` / bool `framecount` differed from ReShade | animated effects (grain, glitch, ping-pong) | ReShade semantics |
| `#if`'d-out technique failed the whole chain | cFlow GenerateNoise, smolbbsoop HDR converters, RadiantGI PCGI_Two | passes through, logged once |
| Missing image texture: black / crash | UIMask, LUT presets | neutral stand-in (identity LUT, white mask, black), warned once; a debug-log line dereferenced the missing path and aborted the app (fixed) |
| UTF-8 BOM | slim DisplayDepth.fx | stripped |
| Paths with spaces / commas / `%` broke the chain list | CRCGI, `Volumetric Fog V2.0.fx`, StageDepthPlus | `%20` / `%2C` / `%25` in effect names |
| Symlinked roots gave `../..` names | sweep roots, user symlinks | names are lexical |
| Graphics pipelines bypassed the pipeline cache | every .fx effect; CRCGI needs 20-80 s of driver compiles on first use | shared pipeline cache, saved after slow builds |
| Textures were private to each effect; ReShade shares same-named textures between effects (and techniques of one file) | LumeniteFX (Kernel feeds LSAO/LSGI/SSSR/TRAA: their output was unchanged before), iMMERSE Launchpad-style suites, multi-technique files like KeepUI | shared by unique name + description, refcounted; image-file textures stay private |
| `.fx`/texture names were case-sensitive | Windows presets (`deband.fx`, `Textures\LUT.png`) | case-insensitive lookup, `\` accepted |

### Imported public presets

Downloaded into `~/.cache/refrakt/fx-presets/` (not committed), imported
with `refrakt preset import` against the sweep root:

| Preset (GitHub repo) | Result |
|---|---|
| SDR.05.Normal (Chadarius/StarCitizenVoiceAtk) | 4/4 techniques (SweetFX), params and order kept |
| ItsArozTTV (Joolace/dbd-reshade) | 3/3 |
| Better look (rjcncpt/starcitizen-remove-green-tint) | 6/6 (SweetFX, prod80, AstrayFX, qUINT) |
| OkamiGameplay (MeynanAneytha/YomigamiOkami-reshade-shaders) | 7/10; KeepUI / GaussianBloom are custom files of that repo (BYO) |
| AcerolaFX_Hasaki (GarrettGunnell/AcerolaFX) | 7 techniques; AFX_Framing is newer than the fetched AcerolaFX; a `+` duplicate noted |
| Deadlock-AO, Warriors, Accessibility, generic_filmic_vr | need iMMERSE or the repos' own custom shaders: listed as missing with a "bring your own" hint; with the repo's ReShade.ini (`--reshade-ini`) its folders are used |
| FLHDE ReShadePreset | `Techniques=` is empty (preset ships disabled): nothing to import, reported |

Run on the static TF2 frame (`tools/visual-qa/static.sh`, post mode,
1920x1080, fixed depth): SDR.05.Normal, ItsArozTTV, OkamiGameplay (7
techniques incl. qUINT MXAO) and Better look built with no errors and change
the image as the preset intends (higher contrast, saturation, warm grade);
GPU time per technique 0.13 to 1.1 ms.

### LumeniteFX on the TF2 frame

GPU ms per technique at 1920x1080 (stats.json; the GPU was shared with other
jobs, so treat these as rough):

| Technique | ms | Notes |
|---|---:|---|
| Kernel (normals, motion, shared by the others) | 0.9-3 | required before LSAO / LSGI / SSSR / TRAA |
| LSAO | 0.3 | visible contact AO under ledges and roofs, no halos |
| LSGI | 0.7 | subtle bounce on a static frame (temporal) |
| PocketAO | 0.7 | standalone (no Kernel), mild AO |
| TRAA | 0.5 | temporal AA; needs motion to judge |
| AnamorphicBloom | 0.8 | |
| SSSR | 0.9 | smeared reflections on wood and fences in TF2: not a default |
| PocketMV | 0.3 | motion vectors only (no visible output) |

CRCGI v3 (pixel shader): 5 to 12 ms at 1920x1080 on the same frame.

### Upstream (fetched, not bundled) sources

**CRCGI** by **FlibbertigibbetLollygagger**
(<https://github.com/FlibbertigibbetLollygagger/CRCGI-Compensated-Radiance-Cascade-SSGI>)
is refrakt's default GI. It is fetched by `refrakt shaders update` /
`refrakt install` from that repo, never bundled. Licence, quoted from its
`LICENSE`:

> CRCGI licence (author's terms)
>
> Do not rip it off as a seperate global illumination shader.
> You are permitted to use the geometry reconstruction code, ideas, etc.
> The only thing that is not allowed is ripping it off and selling it.
> Use anything you want from this project to further your own projects.
> Provided as is, legal gibberish, blah blah. We do not care about that crap over here.
> Go ham on the project if you want to, terms are clear.
> This is an honor based licence, not exclusivity.
> Be honorable.

**LumeniteFX** by **Afzaal (Kaidō)** (<https://github.com/lumenitefx/LumeniteFX>,
AGNYA License: no redistribution outside the author's official links) is
fetched only on `refrakt shaders update lumenitefx`.

## Earlier snapshot (permissive repos only)

Status: **ok** = compiles, SPIR-V valid for Vulkan 1.0; **missing texture** =
compiles, but an image `source` is not in the repo (UIMask.png is the user's
own mask; the AmbientLight dirt/lens images are unlicensed and not fetched),
the texture stays black; **conditional** = the technique only exists under a
different `#if` (e.g. smolbbsoop's HDR converter picks techniques by colour
space, cFlow's noise pass); **failed** = does not compile. "Before" is the
same sweep with the compiler as it was before this wave (it compiled 5 of
these files to SPIR-V that spirv-val rejects, and failed on 4 others).

| Source | Techniques | Compile + valid SPIR-V 1.0 | Missing texture | Conditional (#if'd out) | Failed | Before this wave (ok / failed or invalid) |
|---|---:|---:|---:|---:|---:|---|
| acerola | 34 | 34 | 0 | 0 | 0 | 31 / 3 |
| corgifx | 11 | 11 | 0 | 0 | 0 | 11 / 0 |
| cshade | 31 | 30 | 0 | 1 | 0 | 30 / 0 |
| daodan | 19 | 19 | 0 | 0 | 0 | 19 / 0 |
| filmic | 7 | 7 | 0 | 0 | 0 | 7 / 0 |
| fxshaders | 37 | 36 | 0 | 0 | 1 | 35 / 2 |
| glamarye | 7 | 7 | 0 | 0 | 0 | 7 / 0 |
| insane | 17 | 17 | 0 | 0 | 0 | 16 / 1 |
| niceguy | 11 | 11 | 0 | 0 | 0 | 11 / 0 |
| prod80 | 28 | 28 | 0 | 0 | 0 | 28 / 0 |
| reshade-core | 3 | 1 | 2 | 0 | 0 | 3 / 0 |
| reshade-legacy | 5 | 4 | 1 | 0 | 0 | 5 / 0 |
| smolbbsoop | 6 | 2 | 0 | 4 | 0 | 0 / 6 |
| sweetfx | 31 | 31 | 0 | 0 | 0 | 31 / 0 |
| vort | 2 | 2 | 0 | 0 | 0 | 0 / 2 |
| **total** | **249** | **240** | **3** | **5** | **1** | 234 / 14 |

Only failure left: `fxshaders/Shaders/Pong.fx` includes `DrawText.fxh`, which
ships without a licence in the official set (not fetched).

## Fixes made for this sweep

| Problem | Effects hit | Fix |
|---|---|---|
| `tex2D(s, uv, offset)` / `tex2Dlod(..., offset)` with a loop-variable offset emitted the SPIR-V `Offset` operand, which Vulkan only allows on gathers (VUID-RuntimeSpirv-Offset-10213) | vort_Motion, vort_Static, BilateralComic, GrainSpread | reshadefx: non-constant offsets are added to the coordinates (offset / texture size), like ReShade's D3D9 path |
| `uint2 id : SV_DispatchThreadID` declared the built-in as a 2-vector (VUID-GlobalInvocationId-...-04238) | AcerolaFX_XeGTAO | reshadefx: compute/pixel built-ins are declared full-width and swizzled |
| `bool b; b *= c;` rejected with X3020 (fxc accepts it) | AcerolaFX_Bloom | reshadefx: computed in int, stored back as bool |
| `#include ".\dir\x.fxh"` (Windows separators) | smolbbsoop (2 files) | include fallback looks the path up with `/` and forwards the literal name |
| technique scan picked up words in tooltips (`"place this technique before ..."`) and `#define` bodies | CorgiFX, SweetFX Compare, PD80 Luma Fade, NiceGuy fog, AcerolaFX_Zoom, cLayer | C++ scanner and `refrakt fx list` ignore string contents and preprocessor lines (`refrakt fx list` no longer offers non-existent chain entries) |
| a technique declared in an included header under a macro the `.fx` #defines (`#define PD80_Technique_Name prod80_02_Cinetools_LUT` + `#include "PD80_LUT_v2.fxh"`) was not found at all (2026-12-10) | prod80 Cinetools / Bonus LUT packs | a file without a lexical technique follows its quoted includes next to it and substitutes its simple #defines (C++ scanner and `refrakt fx list`) |
| modules were always SPIR-V 1.3, invalid in Vulkan 1.0 apps (vkcube, older native games) | all | the header version is lowered to what the module needs (1.0 for everything reshadefx emits); `[fx] spirv = 1.0..1.3 \| auto`, `$REFRAKT_FX_SPIRV` |
| sRGB texture views always chained `VkImageViewUsageCreateInfo` (Vulkan 1.1 / VK_KHR_maintenance2) | every effect with an RGBA8 texture (SMAA, MagicBloom, vort_Static) on a 1.0 app | the usage restriction is only chained for RGBA8 *storage* textures, where it is required |

## GPU sample (hidden kwin, vkcube)

`tools/fx-gpu-sample.sh` (kwin_wayland --virtual 1920x1080, vkcube 1280x720
through the build-tree layer in post mode, VK_LAYER_KHRONOS_validation from
the Steam runtime below refrakt, 6 s per effect, RTX 5060 Ti, driver 620.85.02).
vkcube is a Vulkan **1.0** application, so these runs also exercise the SPIR-V
1.0 modules.

Every effect built (`built for 1280x720` in the layer log), vkcube kept running,
no layer errors, and validation reported only the 4 messages the layer also
produces with an **empty chain** (baseline, not fx: `vkGetPhysicalDeviceFeatures2`
/ `vkGetPhysicalDeviceProperties2` called in an API-1.0 instance by the motion
provider / layer, plus a `VkPhysicalDeviceIDProperties` pNext). Before the
image-view fix, SMAA, MagicBloom and vort_Static added 5 more
(VUID-VkImageViewCreateInfo-pNext-pNext).

| Effect | Result | Validation errors (baseline 4) |
|---|---|---:|
| none (empty chain) | alive | 4 |
| sweetfx LumaSharpen | built, alive | 4 |
| sweetfx Vibrance | built, alive | 4 |
| sweetfx SMAA | built, alive | 4 |
| sweetfx CAS (ContrastAdaptiveSharpen) | built, alive | 4 |
| reshade-core Deband | built, alive | 4 |
| reshade-legacy AdaptiveSharpen | built, alive | 4 |
| reshade-legacy MagicBloom | built, alive | 4 |
| fxshaders NeoBloom | built, alive | 4 |
| fxshaders MagicHDR | built, alive | 4 |
| fxshaders GrainSpread | built, alive | 4 |
| prod80 03 FilmicTonemap | built, alive | 4 |
| prod80 04 ColorBalance | built, alive | 4 |
| AcerolaFX Bloom | built, alive | 4 |
| AcerolaFX XeGTAO (compute) | built, alive | 4 |
| Insane BilateralComic | built, alive | 4 |
| Glamarye Fast Effects (with fake GI) | built, alive | 4 |
| vort_StaticEffects | built, alive | 4 |
| CShade CAS | built, alive | 4 |
| Daodan Comic | built, alive | 4 |
| Filmic Uncharted2 | built, alive | 4 |

Forcing `REFRAKT_FX_SPIRV=1.3` on the same vkcube adds
VUID-VkShaderModuleCreateInfo-pCode-08737 (SPIR-V 1.3 in a 1.0 instance), which
is why `auto` is the default. Not checked: the effects' visual output against
ReShade on Windows, depth-dependent effects with a real depth source (vkcube
has none), HDR swapchains.

Known gap: an RGBA8 texture that is also a storage image still gets an sRGB
view with `VkImageViewUsageCreateInfo`, invalid in a Vulkan 1.0 app without
VK_KHR_maintenance2 (none of the sampled effects has one).

## Per technique

<details><summary>249 techniques</summary>

| Status | File | Technique | Note |
|---|---|---|---|
| ok | acerola/Shaders/AcerolaFX_ASCII.fx | AFX_ASCII |  |
| ok | acerola/Shaders/AcerolaFX_Alpha.fx | AFX_Alpha |  |
| ok | acerola/Shaders/AcerolaFX_AutoExposure.fx | AFX_AutoExposure |  |
| ok | acerola/Shaders/AcerolaFX_Bloom.fx | AFX_Bloom |  |
| ok | acerola/Shaders/AcerolaFX_Blur.fx | AFX_Blur |  |
| ok | acerola/Shaders/AcerolaFX_BokehBlur.fx | AFX_BokehBlur |  |
| ok | acerola/Shaders/AcerolaFX_CRT.fx | AFX_CRT |  |
| ok | acerola/Shaders/AcerolaFX_ChromaKey.fx | AFX_ChromaKey |  |
| ok | acerola/Shaders/AcerolaFX_ChromaticAberration.fx | AFX_ChromaticAberration |  |
| ok | acerola/Shaders/AcerolaFX_ColorBlindness.fx | AFX_ColorBlindness |  |
| ok | acerola/Shaders/AcerolaFX_ColorCorrection.fx | AFX_ColorCorrection |  |
| ok | acerola/Shaders/AcerolaFX_ColorSpaces.fx | AFX_ColorSpaceAdjust |  |
| ok | acerola/Shaders/AcerolaFX_Composition.fx | AFX_Composition |  |
| ok | acerola/Shaders/AcerolaFX_DifferenceOfGaussians.fx | AFX_DifferenceOfGaussians |  |
| ok | acerola/Shaders/AcerolaFX_Dither.fx | AFX_Dither |  |
| ok | acerola/Shaders/AcerolaFX_Downscaler.fx | AFX_Downscaler |  |
| ok | acerola/Shaders/AcerolaFX_EdgeDetect.fx | AFX_EdgeDetect |  |
| ok | acerola/Shaders/AcerolaFX_End.fx | AcerolaFXEnd |  |
| ok | acerola/Shaders/AcerolaFX_FXAA.fx | AFX_FXAA |  |
| ok | acerola/Shaders/AcerolaFX_FilmGrain.fx | AFX_FilmGrain |  |
| ok | acerola/Shaders/AcerolaFX_Fog.fx | AFX_Fog |  |
| ok | acerola/Shaders/AcerolaFX_Gamma.fx | AFX_Gamma |  |
| ok | acerola/Shaders/AcerolaFX_Halftone.fx | AFX_Halftone |  |
| ok | acerola/Shaders/AcerolaFX_KuwaharaFilter.fx | AFX_SetupKuwahara |  |
| ok | acerola/Shaders/AcerolaFX_KuwaharaFilter.fx | AFX_KuwaharaFilter |  |
| ok | acerola/Shaders/AcerolaFX_PaletteSwap.fx | AFX_PaletteSwap |  |
| ok | acerola/Shaders/AcerolaFX_PixelSort.fx | AFX_PixelSort |  |
| ok | acerola/Shaders/AcerolaFX_Sharpness.fx | AFX_AdaptiveSharpness |  |
| ok | acerola/Shaders/AcerolaFX_Start.fx | AcerolaFXStart |  |
| ok | acerola/Shaders/AcerolaFX_Tonemapping.fx | AFX_Tonemapping |  |
| ok | acerola/Shaders/AcerolaFX_Vignette.fx | AFX_Vignette |  |
| ok | acerola/Shaders/AcerolaFX_XeGTAO.fx | AFX_SetupSSAO |  |
| ok | acerola/Shaders/AcerolaFX_XeGTAO.fx | AFX_XeGTAO |  |
| ok | acerola/Shaders/AcerolaFX_Zoom.fx | AFX_Zoom |  |
| ok | corgifx/Shaders/AspectRatioMultiGrid.fx | AspectRatioMultiGrid |  |
| ok | corgifx/Shaders/CanvasFog.fx | CanvasFog |  |
| ok | corgifx/Shaders/CanvasMask.fx | BeforeCanvasMask |  |
| ok | corgifx/Shaders/CanvasMask.fx | AfterCanvasMask |  |
| ok | corgifx/Shaders/ColorMask.fx | BeforeColorMask |  |
| ok | corgifx/Shaders/ColorMask.fx | AfterColorMask |  |
| ok | corgifx/Shaders/Flip.fx | Flip |  |
| ok | corgifx/Shaders/FreezeShot.fx | FreezeShot |  |
| ok | corgifx/Shaders/MagnifyingGlass.fx | MagnifyingGlass |  |
| ok | corgifx/Shaders/StageDepthPlus with depth buffer modification/StageDepthPlus_WithDepthBufferMod.fx | StageDepthPlus_WithDepthBufferMod |  |
| ok | corgifx/Shaders/StageDepthPlus.fx | StageDepthPlus |  |
| ok | cshade/shaders/cAutoExposure.fx | CShade_AutoExposure |  |
| ok | cshade/shaders/cBloom.fx | CShade_AutoExposureBloom |  |
| ok | cshade/shaders/cBlurH.fx | CShade_HorizontalBlur |  |
| ok | cshade/shaders/cBlurV.fx | CShade_VerticalBlur |  |
| ok | cshade/shaders/cCAS.fx | CShade_CAS |  |
| ok | cshade/shaders/cCheckerBoard.fx | CShade_CheckerBoard |  |
| ok | cshade/shaders/cDLAA.fx | CShade_DLAA |  |
| ok | cshade/shaders/cDots.fx | CShade_Dots |  |
| ok | cshade/shaders/cEnsor.fx | CShade_Censor |  |
| ok | cshade/shaders/cFXAA.fx | CShade_FXAA |  |
| conditional | cshade/shaders/cFlow.fx | GenerateNoise | technique not in compiled module (#if'd out?) |
| ok | cshade/shaders/cFlow.fx | CShade_Flow |  |
| ok | cshade/shaders/cGhost.fx | CShade_Ghosting |  |
| ok | cshade/shaders/cLayer.fx | cLayer |  |
| ok | cshade/shaders/cLens.fx | CShade_Lens |  |
| ok | cshade/shaders/cLetterBox.fx | CShade_LetterBox |  |
| ok | cshade/shaders/cLipse.fx | CShade_ColorGrade |  |
| ok | cshade/shaders/cMotionBlur.fx | CShade_MotionBlur |  |
| ok | cshade/shaders/cMotionStabilization.fx | CShade_MotionStabilization |  |
| ok | cshade/shaders/cNoiseBlur.fx | CShade_NoiseBlur |  |
| ok | cshade/shaders/cNormalize.fx | CShade_Normalize |  |
| ok | cshade/shaders/cQuantize.fx | CShade_Quantize |  |
| ok | cshade/shaders/cRCAS.fx | CShade_RCAS |  |
| ok | cshade/shaders/cShares.fx | CShade_Main |  |
| ok | cshade/shaders/cSolidColor.fx | CShade_SolidColor |  |
| ok | cshade/shaders/cSpace.fx | CShade_Chromaticity |  |
| ok | cshade/shaders/cThreshold.fx | CShade_Threshold |  |
| ok | cshade/shaders/cTransform.fx | CShade_Transform |  |
| ok | cshade/shaders/kContour.fx | CShade_KinoContour |  |
| ok | cshade/shaders/kDatamosh.fx | CShade_KinoDatamosh |  |
| ok | cshade/shaders/kMirror.fx | CShade_KinoMirror |  |
| ok | daodan/Shaders/AspectRatioComposition.fx | AspectRatioComposition |  |
| ok | daodan/Shaders/ColorIsolation.fx | ColorIsolation |  |
| ok | daodan/Shaders/ColorfulPoster.fx | ColorfulPoster |  |
| ok | daodan/Shaders/Comic.fx | Comic |  |
| ok | daodan/Shaders/HotsamplingHelper.fx | HotsamplingHelper |  |
| ok | daodan/Shaders/MeshEdges.fx | MeshEdges |  |
| ok | daodan/Shaders/MultiTonePoster.fx | MultiTonePoster |  |
| ok | daodan/Shaders/RemoveTint.fx | RemoveTint |  |
| ok | daodan/Shaders/RetroTint.fx | RetroTint |  |
| ok | daodan/Shaders/dev/AdaptiveTint.fx | AdaptiveTint |  |
| ok | daodan/Shaders/dev/ColorIsolation2.fx | ColorIsolation2 |  |
| ok | daodan/Shaders/dev/Composition.fx | CompositionCeterLines |  |
| ok | daodan/Shaders/dev/Composition.fx | CompositionThirds |  |
| ok | daodan/Shaders/dev/Composition.fx | CompositionFifths |  |
| ok | daodan/Shaders/dev/Composition.fx | CompositionGoldenRatio |  |
| ok | daodan/Shaders/dev/Composition.fx | CompositionDiagonals |  |
| ok | daodan/Shaders/dev/DrawOverlay.fx | DrawOverlay |  |
| ok | daodan/Shaders/dev/Stats.fx | CalculateStats_MoveToTop |  |
| ok | daodan/Shaders/dev/Stats.fx | ShowStats_MoveToBottom |  |
| ok | filmic/ACESBakingLab.fx | ACESBakingLab |  |
| ok | filmic/ACESNarkowicz.fx | ACESNarkowicz |  |
| ok | filmic/HaarmPieterDuikerSimple.fx | HaarmPieterDuikerSimple |  |
| ok | filmic/Hejl2015.fx | Hejl2015 |  |
| ok | filmic/HejlALU.fx | HejlALU |  |
| ok | filmic/Reinhard.fx | Reinhard |  |
| ok | filmic/Uncharted2.fx | Uncharted2 |  |
| ok | fxshaders/Shaders/AdaptiveTonemapper.fx | AdaptiveTonemapper |  |
| ok | fxshaders/Shaders/ArcaneBloom.fx | ArcaneBloom |  |
| ok | fxshaders/Shaders/ArtisticVignette.fx | ArtisticVignette |  |
| ok | fxshaders/Shaders/AspectRatioSuite.fx | AspectRatioSuite |  |
| ok | fxshaders/Shaders/CRT_Lottes.fx | CRT_Lottes |  |
| ok | fxshaders/Shaders/CRT_Yee64.fx | CRT_Yee64 |  |
| ok | fxshaders/Shaders/CRT_Yeetron.fx | CRT_Yeetron |  |
| ok | fxshaders/Shaders/Checkerboard.fx | Checkerboard |  |
| ok | fxshaders/Shaders/ColorLab.fx | ColorLab |  |
| ok | fxshaders/Shaders/Cursor.fx | Cursor |  |
| ok | fxshaders/Shaders/DepthAlpha.fx | DepthAlpha |  |
| ok | fxshaders/Shaders/Dither.fx | Dither |  |
| ok | fxshaders/Shaders/Flashlight.fx | Flashlight |  |
| ok | fxshaders/Shaders/FlexibleCA.fx | FlexibleCA |  |
| ok | fxshaders/Shaders/FocalDOF.fx | FocalDOF |  |
| ok | fxshaders/Shaders/FramerateLimiter.fx | FramerateLimiter |  |
| ok | fxshaders/Shaders/GrainSpread.fx | GrainSpread |  |
| ok | fxshaders/Shaders/HexLensFlare.fx | HexLensFlare |  |
| ok | fxshaders/Shaders/LiquidLens.fx | LiquidLens |  |
| ok | fxshaders/Shaders/MBMB.fx | MBMB |  |
| ok | fxshaders/Shaders/MagicHDR.fx | MagicHDR |  |
| ok | fxshaders/Shaders/MinimalColorGrading.fx | MinimalColorGrading |  |
| ok | fxshaders/Shaders/MultiFX.fx | MultiFX |  |
| ok | fxshaders/Shaders/NeoBloom.fx | NeoBloom |  |
| ok | fxshaders/Shaders/NormalMap.fx | NormalMap |  |
| ok | fxshaders/Shaders/Overlay.fx | Overlay |  |
| ok | fxshaders/Shaders/PiecewiseFilmicTonemap.fx | PiecewiseFilmicTonemap |  |
| ok | fxshaders/Shaders/PiecewiseFilmicTonemap.fx | PiecewiseFilmicTonemap_Debug |  |
| fail | fxshaders/Shaders/Pong.fx | Pong | fxshaders/Shaders/Pong.fx(5, 1): preprocessor error: could not open included file 'DrawText.fxh' |
| ok | fxshaders/Shaders/RetroFog.fx | RetroFog |  |
| ok | fxshaders/Shaders/SCurve.fx | SCurve |  |
| ok | fxshaders/Shaders/Sketch.fx | Sketch |  |
| ok | fxshaders/Shaders/TrackingRays.fx | TrackingRays |  |
| ok | fxshaders/Shaders/UnrealLens.fx | UnrealLens |  |
| ok | fxshaders/Shaders/Unsharp.fx | Unsharp |  |
| ok | fxshaders/Shaders/VirtualResolution.fx | VirtualResolution |  |
| ok | fxshaders/Shaders/WhitepointFixer.fx | WhitepointerFixer |  |
| ok | glamarye/Shaders/Detect_menus_and_videos_wrapper.fx | Before |  |
| ok | glamarye/Shaders/Detect_menus_and_videos_wrapper.fx | After |  |
| ok | glamarye/Shaders/Glamayre_Fast_Effects.fx | Glamarye_Fast_Effects_with_Fake_GI |  |
| ok | glamarye/Shaders/Glamayre_Fast_Effects.fx | Glamarye_Fast_Effects_without_Fake_GI |  |
| ok | glamarye/Shaders/fastBlur.fx | fastblur |  |
| ok | glamarye/Shaders/rj_sharpen.fx | rj_sharpen |  |
| ok | glamarye/Shaders/warpsharp.fx | WarpSharp |  |
| ok | insane/Shaders/Bessel_Bloom.fx | Bessel_Bloom |  |
| ok | insane/Shaders/BilateralCS.fx | BilateralCS |  |
| ok | insane/Shaders/BilateralComic.fx | BilateralComic |  |
| ok | insane/Shaders/CMAA_2.fx | CMAA_2 |  |
| ok | insane/Shaders/ContrastStretch.fx | ContrastStretch |  |
| ok | insane/Shaders/DeepFry.fx | DeepFry |  |
| ok | insane/Shaders/Dehaze.fx | DeHaze |  |
| ok | insane/Shaders/GaussianBlurCS.fx | GaussianBlurCS |  |
| ok | insane/Shaders/Halftone.fx | Halftone |  |
| ok | insane/Shaders/LocalContrastCS.fx | LocalContrastCS |  |
| ok | insane/Shaders/Mouse.fx | MouseReplacement |  |
| ok | insane/Shaders/Oilify.fx | Oilify |  |
| ok | insane/Shaders/ReVeil.fx | ReVeil_Top |  |
| ok | insane/Shaders/ReVeil.fx | ReVeil_Bottom |  |
| ok | insane/Shaders/SharpContrast.fx | SharpContrast |  |
| ok | insane/Shaders/UIMaskCreator.fx | UIMaskCreator |  |
| ok | insane/Shaders/VRS_Map.fx | VariableRateShading |  |
| ok | niceguy/Shaders/DynamicRaindrops.fx | DynamicRaindrops |  |
| ok | niceguy/Shaders/FastSharp.fx | FastSharp |  |
| ok | niceguy/Shaders/HoleFiller.fx | HoleFiller |  |
| ok | niceguy/Shaders/NGLighting.fx | NGLighting |  |
| ok | niceguy/Shaders/NiceGuy_Lamps.fx | NGLamps |  |
| ok | niceguy/Shaders/Rim.fx | Rim |  |
| ok | niceguy/Shaders/Scatter.fx | Scatter1 |  |
| ok | niceguy/Shaders/Scatter.fx | Scatter |  |
| ok | niceguy/Shaders/SlowSharp.fx | SlowSharp |  |
| ok | niceguy/Shaders/Volumetric Fog V2.0.fx | VolumetricFogV2 |  |
| ok | niceguy/Shaders/VolumetricFog.fx | VolumetricFog |  |
| ok | prod80/Shaders/PD80_01A_RT_Correct_Contrast.fx | prod80_01A_RT_Correct_Contrast |  |
| ok | prod80/Shaders/PD80_01B_RT_Correct_Color.fx | prod80_01B_RT_Correct_Color |  |
| ok | prod80/Shaders/PD80_01_Color_Gamut.fx | prod80_01_Color_Gamut |  |
| ok | prod80/Shaders/PD80_02_Bloom.fx | prod80_02_Bloom |  |
| ok | prod80/Shaders/PD80_02_LUT_Creator.fx | prod80_02_LUT_Creator |  |
| ok | prod80/Shaders/PD80_03_Color_Space_Curves.fx | prod80_03_Color_Space_Curves |  |
| ok | prod80/Shaders/PD80_03_Curved_Levels.fx | prod80_03_CurvedLevels |  |
| ok | prod80/Shaders/PD80_03_Filmic_Adaptation.fx | prod80_03_FilmicTonemap |  |
| ok | prod80/Shaders/PD80_03_Levels.fx | prod80_03_Levels |  |
| ok | prod80/Shaders/PD80_03_Shadows_Midtones_Highlights.fx | prod80_03_Shadows_Midtones_Highlights |  |
| ok | prod80/Shaders/PD80_04_BlacknWhite.fx | prod80_04_Black_and_White |  |
| ok | prod80/Shaders/PD80_04_Color_Balance.fx | prod80_04_ColorBalance |  |
| ok | prod80/Shaders/PD80_04_Color_Gradients.fx | prod80_04_ColorGradient |  |
| ok | prod80/Shaders/PD80_04_Color_Isolation.fx | prod80_04_ColorIsolation |  |
| ok | prod80/Shaders/PD80_04_Color_Temperature.fx | prod80_04_ColorTemperature |  |
| ok | prod80/Shaders/PD80_04_Contrast_Brightness_Saturation.fx | prod80_04_ContrastBrightnessSaturation |  |
| ok | prod80/Shaders/PD80_04_Magical_Rectangle.fx | prod80_04_Magical_Rectangle |  |
| ok | prod80/Shaders/PD80_04_Saturation_Limit.fx | prod80_04_Saturation_Limiter |  |
| ok | prod80/Shaders/PD80_04_Selective_Color.fx | prod80_04_SelectiveColor |  |
| ok | prod80/Shaders/PD80_04_Selective_Color_v2.fx | prod80_04_SelectiveColor_v2 |  |
| ok | prod80/Shaders/PD80_04_Technicolor.fx | prod80_04_Technicolor |  |
| ok | prod80/Shaders/PD80_05_Sharpening.fx | prod80_05_LumaSharpen |  |
| ok | prod80/Shaders/PD80_06_Chromatic_Aberration.fx | prod80_06_ChromaticAberration |  |
| ok | prod80/Shaders/PD80_06_Depth_Slicer.fx | prod80_06_Depth_Slicer |  |
| ok | prod80/Shaders/PD80_06_Film_Grain.fx | prod80_06_FilmGrain |  |
| ok | prod80/Shaders/PD80_06_Luma_Fade.fx | prod80_06_LumaFade_Start |  |
| ok | prod80/Shaders/PD80_06_Luma_Fade.fx | prod80_06_LumaFade_End |  |
| ok | prod80/Shaders/PD80_06_Posterize_Pixelate.fx | prod80_06_Posterize_Pixelate |  |
| ok | reshade-core/Shaders/Deband.fx | Deband |  |
| ok-tex | reshade-core/Shaders/UIMask.fx | UIMask_Top | [MaskTex <- UIMask.png: not found] |
| ok-tex | reshade-core/Shaders/UIMask.fx | UIMask_Bottom | [MaskTex <- UIMask.png: not found] |
| ok | reshade-legacy/Shaders/AdaptiveSharpen.fx | AdaptiveSharpen |  |
| ok-tex | reshade-legacy/Shaders/AmbientLight.fx | AmbientLight | [dirtTex <- Dirt.png: not found] [dirtOVRTex <- DirtOVR.png: not found] [dirtOVBTex <- DirtOVB.png: not found] [lensDBTex <- LensDB.png: not found] [lensDB2Tex <- LensDB2.png: not found] [lensDOVTex <- LensDOV.png: not found] [lensDUVTex <- LensDUV.png: not found] |
| ok | reshade-legacy/Shaders/Colourfulness.fx | Colourfulness |  |
| ok | reshade-legacy/Shaders/FakeMotionBlur.fx | MotionBlur |  |
| ok | reshade-legacy/Shaders/MagicBloom.fx | MagicBloom |  |
| conditional | smolbbsoop/Shaders/smolbbsoop_HDR_Converter.fx | LinearTosRGB | technique not in compiled module (#if'd out?) |
| conditional | smolbbsoop/Shaders/smolbbsoop_HDR_Converter.fx | sRGBToLinear | technique not in compiled module (#if'd out?) |
| conditional | smolbbsoop/Shaders/smolbbsoop_HDR_Converter.fx | HDR10ToSDR | technique not in compiled module (#if'd out?) |
| conditional | smolbbsoop/Shaders/smolbbsoop_HDR_Converter.fx | SDRToHDR10 | technique not in compiled module (#if'd out?) |
| ok | smolbbsoop/Shaders/smolbbsoop_HDR_Converter.fx | CompilationErrorsRGB |  |
| ok | smolbbsoop/Shaders/smolbbsoop_RadialBlur.fx | RadialBlur |  |
| ok | sweetfx/Shaders/SweetFX/ASCII.fx | ASCII |  |
| ok | sweetfx/Shaders/SweetFX/Border.fx | Border |  |
| ok | sweetfx/Shaders/SweetFX/CAS.fx | ContrastAdaptiveSharpen |  |
| ok | sweetfx/Shaders/SweetFX/CRT.fx | AdvancedCRT |  |
| ok | sweetfx/Shaders/SweetFX/Cartoon.fx | Cartoon |  |
| ok | sweetfx/Shaders/SweetFX/ChromaticAberration.fx | CA |  |
| ok | sweetfx/Shaders/SweetFX/ColorMatrix.fx | ColorMatrix |  |
| ok | sweetfx/Shaders/SweetFX/Compare.fx | Capture |  |
| ok | sweetfx/Shaders/SweetFX/Compare.fx | Restore |  |
| ok | sweetfx/Shaders/SweetFX/Compare.fx | Compare |  |
| ok | sweetfx/Shaders/SweetFX/Curves.fx | Curves |  |
| ok | sweetfx/Shaders/SweetFX/DPX.fx | DPX |  |
| ok | sweetfx/Shaders/SweetFX/FXAA.fx | FXAA |  |
| ok | sweetfx/Shaders/SweetFX/FakeHDR.fx | HDR |  |
| ok | sweetfx/Shaders/SweetFX/FilmGrain.fx | FilmGrain |  |
| ok | sweetfx/Shaders/SweetFX/Layer.fx | Layer |  |
| ok | sweetfx/Shaders/SweetFX/Levels.fx | Levels |  |
| ok | sweetfx/Shaders/SweetFX/LiftGammaGain.fx | LiftGammaGain |  |
| ok | sweetfx/Shaders/SweetFX/LumaSharpen.fx | LumaSharpen |  |
| ok | sweetfx/Shaders/SweetFX/Monochrome.fx | Monochrome |  |
| ok | sweetfx/Shaders/SweetFX/Nostalgia.fx | Nostalgia |  |
| ok | sweetfx/Shaders/SweetFX/SMAA.fx | SMAA |  |
| ok | sweetfx/Shaders/SweetFX/Sepia.fx | Tint |  |
| ok | sweetfx/Shaders/SweetFX/Splitscreen.fx | Before |  |
| ok | sweetfx/Shaders/SweetFX/Splitscreen.fx | After |  |
| ok | sweetfx/Shaders/SweetFX/Technicolor.fx | Technicolor |  |
| ok | sweetfx/Shaders/SweetFX/Technicolor2.fx | Technicolor2 |  |
| ok | sweetfx/Shaders/SweetFX/Template.fx | Template |  |
| ok | sweetfx/Shaders/SweetFX/Tonemap.fx | Tonemap |  |
| ok | sweetfx/Shaders/SweetFX/Vibrance.fx | Vibrance |  |
| ok | sweetfx/Shaders/SweetFX/Vignette.fx | Vignette |  |
| ok | vort/Shaders/vort_Motion.fx | vort_MotionEffects |  |
| ok | vort/Shaders/vort_Static.fx | vort_StaticEffects |  |

</details>

# ReShade .fx support

Every `technique` of every `.fx` below a shader root is one chain entry named
`fx:<path relative to its root>:<Technique>`, so a multi-technique file gives
several independent entries. Spaces, `,` and `%` in the path are written
`%20`, `%2C`, `%25` (chain lists split on commas and spaces):
`fx:My%20Shaders/Volumetric%20Fog%20V2.0.fx:VolumetricFog`.

Shader roots, searched in this order (first match wins on a name clash):

1. the user root `~/.local/share/refrakt/shaders` (`$REFRAKT_SHADER_DIR`
   overrides): `refrakt fx fetch` and `refrakt shaders update` write here;
2. the bundled root (`effects/third_party/` in the source tree, installed to
   `<datadir>/refrakt/fx-bundled`; `$REFRAKT_FX_BUNDLED_DIR` overrides):
   `reshade-core`, `reshade-legacy`, `sweetfx`, `prod80`, about 90 techniques
   that work with no download (THIRD_PARTY.md lists files and licences);
3. `[fx] shader_dir`;
4. `[fx] search_paths` (ReShade's `EffectSearchPaths`, e.g. a game's
   `reshade-shaders/Shaders`).

Each effect gets its own root's include directories first, then those of the
other roots, so `#include "ReShade.fxh"` works from any folder.

```
refrakt fx sources                 # known repos + licences (+ upstream sources)
refrakt fx fetch                   # default set: reshade-core vort prod80 sweetfx fxshaders
refrakt fx fetch all               # every listed permissive repo
refrakt fx list [--credits]        # chain entry names (grouped by source, author, licence)
refrakt fx import MyPreset.ini     # ReShade preset -> straight into refrakt.ini
refrakt preset import MyPreset.ini [--reshade-ini ReShade.ini] [--name N] [--apply]
refrakt shaders update | status    # upstream sources (CRCGI), see below
refrakt effects                    # built-in effects + credits for the .fx sources
```

`refrakt fx fetch` only lists repos with a permissive licence (MIT, BSD, CC0);
the licence is re-checked through the GitHub API at fetch time and the repo is
skipped if it changed. Repos without a licence (qUINT, iMMERSE, the official
`reshade-shaders` set as a whole) are not offered: bring your own copy and add
it to `[fx] search_paths` (or import a preset with `--reshade-ini`, which does
that for you). `ReShadeUI.fxh` is replaced by refrakt's own MIT-0
implementation of its macro interface.

## Importing ReShade presets

`refrakt preset import Game.ini` turns a ReShade preset into a refrakt preset
(`~/.config/refrakt/presets/<name>.ini`, listed by `refrakt preset list`,
applied with `refrakt preset apply` / `refrakt run --preset`); `--apply`
applies it right away, `-n` prints it. `refrakt fx import` writes the same
result straight into refrakt.ini (`--append` keeps the current chain).

- `Techniques=` (`Name@File.fx`, or the old name-only form) is the enabled
  set; `TechniqueSorting=` gives the order (enabled techniques missing from it
  go last). The chain is written with `order = manual`.
- `[File.fx]` sections become `[effect.fx:<rel>:<Technique>]` params for every
  technique of that file; `a,b,c` vectors become `.x .y .z`. String uniforms
  are skipped (noted).
- `PreprocessorDefinitions=` at the top -> `[fx] defines`; inside a
  `[File.fx]` section (ReShade 5+) -> `[fx] defines.<rel>` (only that file).
- ReShade 6 duplicates (`File.fx+Name` / `[File.fx+Name]`) are one instance in
  refrakt: the first one is used, the duplicate is reported.
- `Key*` toggle shortcuts are ignored (reported).
- `ReShade.ini` (or `dxgi.ini` / `d3d9.ini` / `opengl32.ini` /
  `vulkan-1.ini` / `ReShade64.ini` next to the preset, or `--reshade-ini`):
  `[GENERAL] EffectSearchPaths` -> `[fx] search_paths`, `TextureSearchPaths`
  -> `[fx] texture_paths`, `PreprocessorDefinitions` -> `[fx] defines`
  (before the preset's). Relative paths are relative to that ini, `\**`
  means recursive, Proton paths `Z:\home\...` are mapped to `/home/...`, other
  drive letters are skipped. Files found under those paths are preferred over
  same-named files in refrakt's roots.
- `.fx` names are matched case-insensitively, in any subfolder of any root.
  A technique whose file is not installed is listed with where it comes from
  (`refrakt fx fetch <repo>` for permissive repos, "bring your own" for
  qUINT / iMMERSE / custom game repos) and left out of the chain; re-import
  after adding it.

Applying a preset that has an `[fx]` section replaces `[fx] defines` and
`defines.*`, and adds its `search_paths` / `texture_paths` to yours.

## refrakt.ini

```ini
[general]
chain = fx:sweetfx/Shaders/SweetFX/LumaSharpen.fx:LumaSharpen, vignette
[fx]
defines = SMAA_PRESET=2, MixedCase_Macro=1   ; case kept
reshade_depth_input_is_reversed = 1          ; one key per macro, upper-cased
defines.SMAA.fx = SMAA_USE_DEPTH=1           ; only for files ending in SMAA.fx
search_paths = /games/x/reshade-shaders/Shaders/**, ~/my-fx   ; ** = recursive
texture_paths = /games/x/reshade-shaders/Textures
shader_dir = /path/to/more/shaders           ; extra root (optional)
spirv = auto                                 ; SPIR-V target: auto (lowest, 1.0) or 1.0..1.3
[effect.fx:sweetfx/Shaders/SweetFX/LumaSharpen.fx:LumaSharpen]
sharp_strength = 0.65                        ; uniform names, case-insensitive
VibranceRGBBalance.y = 0.5                   ; vector components .x .y .z .w
```

`defines.<file>` matches the trailing path components, case-insensitively
(`defines.SMAA.fx`, `defines.Shaders/SweetFX/SMAA.fx`). Changing `[fx]`
defines or paths recompiles the affected effects on the next frame.

## Runtime behaviour

- **Depth.** refrakt has linear depth (0 = near, 1 = far) from the depth
  provider. By default it is `1 - inverse depth`; `[fx] depth_ratio = R`
  (R > 1) makes it view-proportional instead, `1 / (1 + inv * (R - 1))`
  (near = 1/R, far = 1, the pseudo view space of refrakt's own depth
  effects), which effects that rebuild positions as `uv * depth` need
  (CRCGI, LumeniteFX; the Cinematic-GI preset sets 40). That linear depth is
  written into ReShade's depth texture encoded the way the
  effect's own `RESHADE_DEPTH_*` defines say it must be decoded: the helper
  pass inverts `ReShade.fxh`'s `GetLinearizedDepth` (multiplier,
  logarithmic, reversed, far plane, upside-down, mirrored, scale, offset,
  pixel offset). Every `RESHADE_DEPTH_*` macro is predefined with ReShade's
  defaults (`..._IS_REVERSED = 1`, `FAR_PLANE = 1000`), so effects that
  test them with `#if` compile as in ReShade. Consequence: depth defines
  copied from a Windows ReShade.ini for a specific game are harmless here;
  whatever they say, the effect sees refrakt's depth correctly oriented and
  scaled. There is no per-game depth tuning to do.
  - Injector mode (`refrakt inject`, native Vulkan/Proton games): the depth is
    the game's own depth buffer, picked and linearised by the layer
    (docs/injector.md), so it has real geometry and the effect sees the same
    surfaces ReShade would.
  - Post mode (`refrakt run` / gamescope, any app): the depth is estimated
    from the image by refraktd (a depth model), so it is relative and smooth;
    AO / GI / DOF effects work but look softer than with engine depth. Without
    refraktd running there is no depth (texture reads far, `bufready_depth`
    stays false).
- **Colour space.** `BUFFER_COLOR_SPACE` is 1 (sRGB, `BUFFER_COLOR_BIT_DEPTH`
  8) for SDR swapchains and 2 (scRGB, 16 bit, `BUFFER_COLOR_FORMAT` RGBA16F)
  when refrakt runs in its linear HDR working space; the effect recompiles if
  that changes. HDR10 / PQ (3) is not offered.
- **Techniques that `#if` themselves out** with the current defines or colour
  space (e.g. smolbbsoop's HDR converter, cFlow's noise pass) pass the image
  through unchanged and log once instead of failing the chain.
- **Missing textures** (a user mask, a LUT a preset expects): logged once and
  replaced by a neutral stand-in: an identity LUT for textures named `*lut*`
  with LUT-strip dimensions (or 3D), white for `*mask*`, black otherwise.
  Searched next to the .fx, in `Textures/` dirs, `[fx] texture_paths`, then
  anywhere below the root, file names case-insensitive, `\` separators
  accepted.
- **Uniforms** follow ReShade's semantics: `timer` in ms (no wrap),
  `frametime` in ms, `framecount` (a `bool` gets "even frame"), `random`
  (integers in `[min, max]`, per component), `pingpong` (starts from the
  initializer, random step range when `step.y != 0`, `smoothing` slows the
  ends), `date`, `mousepoint`, `mousedelta`, `mousebutton`, `mousewheel`,
  `key` (held / press / toggle), `bufready_depth`; overlay/screenshot sources
  read 0. Mouse/keys come from `refrakt::fx::setInputState`, fed by the layer
  from evdev while an `fx:*` effect is in the chain (layer/src/input_feed.cpp;
  needs the `input` group). `mousepoint` is an estimate: relative counts
  integrated from the image centre and clamped. Keyboards are opened only for
  that time; `[input] keyboard = off` keeps them closed, `[input] fx = off`
  disables the feed.
- **Shared textures.** As in ReShade, a texture declared with the same name
  (namespace included) and description in several effects, or in several
  techniques of one file, is one image: suites like LumeniteFX (Kernel writes
  normals and motion, LSAO / LSGI read them) work. Put the writer first in the
  chain. Image-file textures are private.
- **Motion vectors for .fx.** Temporal ReShade effects read motion from a
  shared texture that a separate motion-estimation effect writes. refrakt
  fills the common ones from its own motion provider (NVOF or the compute
  fallback, see providers/motion/README.md), so they work without such an
  effect in the chain. Bound by name (RG16F, full resolution, delta UV:
  `prev_uv = uv + mv`, the convention all of them share):
  `texMotionVectors` (global), `Deferred::MotionVectorsTex` (iMMERSE
  Launchpad's name) and `MotVectTexVort` (vort). A technique that samples one
  of them asks for the motion provider (optional need: it still runs, with
  zero motion, when `[motion] enabled = false` or the provider is down);
  refrakt converts px offsets to UV once per frame per texture. If any effect
  in the chain renders or stores into that texture itself (vort_Motion in its
  default `V_MV_MODE=1`, a Launchpad-style effect), refrakt leaves it alone and
  the writer's motion is used. To use refrakt's motion instead: vort
  `[fx] defines = V_MV_MODE=3` (reads `texMotionVectors`, skips its own
  estimation); NiceGuy NGLighting / Scatter read `MotVectTexVort` by default
  (`MV_METHOD=0`), so they get refrakt's motion when no vort motion pass runs.
  Not bound: LumeniteFX's `Kernel::tFlow` (1/8 res, written by its own
  Kernel) and the `: MOTION` semantic of ReShade add-ons (REST; game-specific
  encoding).
- **Building is asynchronous.** A big effect's pipelines (CRCGI: 55 passes,
  20 to 80 s of driver compiles the first time, a few seconds from the
  pipeline caches) are built on a worker thread; the game keeps presenting
  with the previous chain (or unprocessed frames) and the new chain is swapped
  in once everything is built (`chain: ... (built in N s)` in the log). A
  resize, colour-space or `[fx]` define change rebuilds the effect the same way
  (it passes frames through meanwhile). refrakt writes its pipeline cache right
  after a slow build, so the next start is fast. `REFRAKT_SYNC_BUILD=1` builds
  in the present path instead (old behaviour, for offline tools).
- Image-file textures (PNG/JPEG/BMP/TGA/PSD/GIF/HDR/PNM via stb_image),
  resized to the declared size; 3D textures from a horizontal slice strip;
  `texture1D` / `texture3D` (+ storage, mipmaps).
- Case-insensitive `#include` fallback, `\` in include paths, UTF-8 BOMs,
  legacy `tex2Doffset` / `tex2Dgather`.

## Upstream shaders: `refrakt shaders`

Some shaders refrakt uses may not be redistributed, so they are downloaded
from the author's repo instead of being bundled. The list is data
(`UPSTREAM` in cli/refrakt_fx.py: repo, branch, pinned commit, licence,
`bundle: False`, `fetch: "upstream-latest"`, `install`):

- `refrakt shaders update [name...]` downloads the newest commit into the
  user shader root (`$XDG_DATA_HOME/refrakt/shaders/<name>`, or
  `$REFRAKT_SHADER_DIR/<name>`), applies `data/shader-patches/<name>/*.patch`
  if any, compiles the required files with `refrakt-fx-check`, and installs
  it with its licence file and `.refrakt-source.json` (commit, fetch time,
  whether it is the pin). If the newest commit does not compile, or GitHub is
  unreachable, the pinned known-good commit is used (or the installed copy is
  kept). Without names it updates the install-time sources plus whatever is
  installed.
- `refrakt install` runs it (`--no-shaders` skips, `REFRAKT_OFFLINE=1` too).
- `refrakt run` starts a detached background check at most once a day
  (timestamp `~/.cache/refrakt/shaders-update.stamp`, log next to it), only if
  an upstream source is already installed; it never delays or fails the run.
- `refrakt shaders status` shows what is installed.

| Source | Fetched | Notes |
|---|---|---|
| `crcgi` | at install, kept current | refrakt's default GI (`fx:crcgi/CRCGI_v3.fx:CRCGI_v3`, used by the Cinematic-GI preset). The pixel-shader build, installed under upstream's install names: `CRCGI_v3.fx` (= `Pixel Shaders/CRCGI_v3_PixelShader.fx`), `CTAO.fx`, `CRCGI_Tonemapper.fx`; the compute build needs the author's ReShade add-on and is not fetched |
| `lumenitefx` | only on `refrakt shaders update lumenitefx` | LSGI, LSAO, SSSR, TRAA, PocketAO, PocketMV, AnamorphicBloom, Kernel |

### Credits

**CRCGI** (Compensated Radiance Cascade Global Illumination) is by
**FlibbertigibbetLollygagger**:
<https://github.com/FlibbertigibbetLollygagger/CRCGI-Compensated-Radiance-Cascade-SSGI>.
It is fetched from that repo, not bundled with refrakt. Its licence, quoted
in full from the repo's `LICENSE`:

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

**LumeniteFX** is by **Afzaal (Kaidō)**: <https://github.com/lumenitefx/LumeniteFX>,
AGNYA License rev 1.4 (redistribution only through the author's official
links), so refrakt only ever downloads it from that repo when you ask for it.

Bundled and fetchable repos and their authors: `refrakt fx sources`,
`refrakt fx list --credits`, THIRD_PARTY.md.

## Curated effects (pulled at install)

Besides the bundled set, refrakt pulls a short, hand-picked list of the best
third-party effects at install time: one winner per job, only where it beats
or adds to refrakt's built-ins and the bundled SweetFX / prod80 files. Nothing
depth-based (refrakt's own AI-depth GTAO / ssao / fog / DOF / sharpen cover
that) and nothing temporal. The list is data (`CURATED_PACKS` / `CURATED` in
cli/refrakt_fx.py: repo, pinned commit, file list, licence, category,
default, measured cost, why):

- `refrakt install` / `refrakt shaders update` fetch the default entries (and
  refresh anything curated that is installed). `refrakt shaders update
  <entry|pack|curated-all>` adds opt-in ones; `refrakt fx sources` lists them,
  `refrakt shaders status` shows what is installed.
- Each pack is downloaded at its pinned commit (never "latest": a new upstream
  commit is a new curation), the licence is re-checked (the licence file, or
  each file's header, must still say what the manifest says, else nothing is
  installed), only the listed files plus the licence file are copied,
  unmodified, to `<shader root>/curated/<pack>/<upstream path>`, and every
  entry is compiled with `refrakt-fx-check`; an entry that does not compile is
  left out. Third-party code never enters refrakt's repository.
- Chain names: `fx:curated/<pack>/<path>:<Technique>`, e.g.
  `fx:curated/prod80/Shaders/PD80_02_Cinetools_LUT.fx:prod80_02_Cinetools_LUT`.

Cost: GPU ms per frame, RTX 5060 Ti, on a TF2 frame through the hidden
harness (tools/visual-qa/static.sh; median of many frames on a shared GPU,
so treat as upper bounds; for reference the built-in `clarity` is 0.18 / 0.85
and `tonemap` 0.04 / 0.17 in the same runs). Before/after sheets:
`$REFRAKT_QA_DIR/fx-curated/`.

| Entry | Category | Default | Licence | 1080p / 4K ms | Why chosen |
|---|---|---|---|---|---|
| `pd80-cinetools-lut` (prod80, `PD80_02_Cinetools_LUT.fx`) | LUT | on | MIT | 0.15 / 1.1-3.0 | 31 named film looks (FilmicGold, teal-orange, matte, B&W, ...) from one 64³ LUT strip, intensity + per-channel blend, dithered. Built-in `lut_apply` applies one LUT you supply; this ships the looks |
| `insane-localcontrast` (LordOfLunacy, `LocalContrastCS.fx`) | clarity / local contrast | on | CC0-1.0 | 0.34 / 1.24 | compute-shader local histogram equalisation (CLAHE-like): punchier, even local contrast with no visible halos at the defaults. Built-in `clarity` stays the light unsharp-mask option |
| `brussell-eyeadaption` (brussell, `EyeAdaption.fx`) | tonemap / exposure | on | CC-BY-4.0 | 0.18 / 0.84 | auto exposure that adapts over time (centre-weighted trigger, separate brighten/darken limits). Built-in `tonemap` is a fixed curve with no adaptation |
| `fx-aspect-ratio` (luluco250 FXShaders, `AspectRatioSuite.fx`) | utility | opt-in | MIT | 0.17 / 0.64 | letterbox / pillarbox to any ratio (2.39:1 bars, 4:3 on a wide screen); no built-in equivalent |

Jobs with no new pick, and why:

- **Sharpen**: AMD CAS (SweetFX `CAS.fx`, MIT, AMD's FidelityFX port) is
  already bundled and is the best non-depth sharpener; refrakt's `sharpen` is
  the depth-aware one. SharpContrast, Fubax FilmicAnamorphSharpen and
  AstrayFX Smart_Sharp all need depth.
- **Colour grading / curves / levels**: the prod80 suite (curves, levels,
  colour balance, selective colour, ...) and SweetFX Curves / Levels /
  LiftGammaGain are bundled; nothing else is better.
- **Film looks / grain / vignette / chromatic aberration**: built-in
  `film_grain`, `vignette`, `chromatic_aberration` plus prod80 film grain and
  CA (bundled) cover it.
- **Bloom**: FXShaders NeoBloom was not visibly better than the built-in
  `bloom` on SDR frames and costs more.
- **AA**: SMAA (SweetFX) is bundled; CMAA2 (Insane, Apache-2.0) gave no
  visible gain over it.
- **HDR analysis / tools**: the only one worth having (Lilium's) is copyleft,
  so it is in the from-author tier below.

Tested and dropped: prod80 Bonus LUT pack (a second, 11 MB LUT pack;
Cinetools already covers the looks), FXShaders AdaptiveTonemapper (washes the
image out at its defaults), Insane ReVeil / Dehaze / SharpContrast and Fubax
FilmicAnamorphSharpen (depth-based), NeoBloom and CMAA2 (above).

Whole permissive repos
(vort, AcerolaFX, CShade, Glamarye, NiceGuy, CorgiFX, Daodan, ...) remain
available with `refrakt fx fetch <repo>`; they were surveyed but their best
effects are depth-based or temporal, stylistic, or overlap the above.

### Two tiers: curated and from the author

The manifest has two tiers (`"tier"` on each pack in `CURATED_PACKS`):

| | Tier 1: curated | Tier 2: from the author |
|---|---|---|
| Licences | permissive or attribution CC (MIT, CC0, CC-BY, ...) | forbids redistribution or modification, has no licence, or is copyleft (iMMERSE, Fubax OCL, Lilium GPL-3.0) |
| Installed | default entries at install, the rest on request | never by default: only `refrakt shaders update <pack> --accept-licence`, or the panel's Settings > "Effects from their authors" toggle |
| Consent | none needed | the licence summary and "downloaded from <author> for your personal use" are shown first (CLI: printed when `--accept-licence` is missing; panel: a confirm dialog) |
| Source | the author's repo at a pinned commit | the same, and nothing else: never mirrored, stored in refrakt's repo, or patched |
| Location | `<shader root>/curated/<pack>/` | `<shader root>/from-author/<pack>/` |
| Not `curated-all` | | `curated` / `curated-all` never include tier 2 |

Both tiers copy the listed files byte-for-byte, re-check the licence marker
at the pinned commit, and compile every entry with `refrakt-fx-check`. A
tier-2 entry that does not compile is not fixed: it is recorded as
`incompatible` in the pack's `.refrakt-source.json` and not used. If an
effect needs a define (Lilium wants `__RESHADE__=60500`; refrakt reports
6.4), the install prints the `[fx] defines.<file> = ...` line to add instead
of editing the file. Presets that use a tier-2 effect stay hidden until it is
installed (`refrakt preset list --all` says why). `refrakt shaders list
--json` is the panel's view of both tiers.

tools/check-licences.sh still keeps every copyleft mention out of the repo's
code; the one exception is cli/refrakt_fx.py, and only on lines that are a
`"licence"`, `"licence_marker"` or `"licence_summary"` metadata value.

Tier-2 picks (same bar as tier 1: QA'd in the hidden harness, ms on a TF2
frame at 1080p / 4K, RTX 5060 Ti shared with a training job, so upper bounds;
sheets `$REFRAKT_QA_DIR/fx-curated/author-*.jpg`):

| Entry | Category | Licence | 1080p / 4K ms | Why / overlap |
|---|---|---|---|---|
| `immerse-filmgrain` (iMMERSE, `MartysMods_FILMGRAIN.fx`) | film | iMMERSE licence (no public redistribution) | 0.34 / 1.10 | physically based film emulation (halide grain size, dispersion, toe / shoulder; or digital ISO noise; mono or colour stock). Built-in `film_grain` is a cheap additive noise. Defaults to black and white |
| `immerse-solaris` (iMMERSE, `MartysMods_SOLARIS.fx`) | bloom | same | 0.49 / ~1.9 (scaled) | energy-conserving wide bloom with a depth mask (needs refrakt's AI depth; skipped without). Built-in `bloom` is cheaper but barely visible at its defaults |
| `lilium-analysis` (Lilium, `lilium__hdr_and_sdr_analysis.fx`) | HDR tools | GPL-3.0 | 0.9 / 2.1-3.5 | CIE gamut diagram, luminance waveform / heatmap, max / avg nits, gamut shares. No built-in equivalent |
| `fubax-perfect-perspective` (Fubax, `PerfectPerspective_Fisheye.fx`) | utility | OCL 1.1 + SWAtt 1 | 0.19 / 0.88 | perceptual projection for high FOV (no stretched edges), or a controlled fisheye. No built-in equivalent |

Evaluated for tier 2 and dropped: qUINT Lightroom (no gain over the
built-in `color_grade` plus the bundled prod80 curves / selective colour),
AstrayFX Clarity by Ioxa (barely visible at its defaults; built-in `clarity`
and LocalContrastCS cover it), iMMERSE SHARPEN and qUINT sharp (depth-aware;
CAS / refrakt's sharpen cover it), iMMERSE MXAO, qUINT MXAO / SSR (refrakt's
GTAO), iMMERSE SMAA (SMAA is bundled), AstrayFX Smart_Sharp (CC BY-ND,
depth-based). iMMERSE Launchpad (its motion / normals prepass) compiles since
the Windows-path include fix but is not offered: refrakt already shares its
own motion vectors.

## Checking

`build/fx/refrakt-fx-check [root] [--validate] [--tsv FILE] [--spirv 1.0]
[-D NAME=VALUE] [-I DIR]` compiles every .fx below a root without a GPU
(`--validate` runs spirv-val on every module; techniques that only exist in
HDR are retried with `BUFFER_COLOR_SPACE=2` and reported `ok-hdr`). Results
for the public repos: docs/reshade-compat.md. `$REFRAKT_FX_SPIRV` overrides
`[fx] spirv`. `__RESHADE_FXC__` is left undefined like in ReShade itself.

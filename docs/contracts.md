# Module contracts (parallel build)

Every module is built at the same time by a different person. Code against these
contracts, not against each other's files. The integrator will reconcile small
mismatches; big ones mean someone ignored this document.

All C++ is C++20, namespace `refrakt`, headers in `include/refrakt/`, SPDX MIT-0.
Vulkan via system headers only. No exceptions across module boundaries
(return `bool`/`VkResult`/`std::optional`). Logging: `refrakt::log(Level, fmt, ...)`
from `include/refrakt/log.h` (owned by core).

## Directory ownership

| Dir | Owner module | Produces |
|---|---|---|
| `core/`, `include/refrakt/{log,config,chain,effect,provider,frame}.h` | core | static lib `refrakt_core` |
| `layer/` | layer | `libVkLayer_refrakt.so` + manifest |
| `shaders/effects/` | effects | GLSL compute shaders + `effects.json` metadata |
| `providers/motion/` | motion | motion provider (lib + shaders) |
| `providers/analysis/` | analysis | scene-cut, HUD mask, luma pyramid providers |
| `effects/temporal/` | temporal | TAA / stabiliser effect |
| `fx/` | reshadefx | ReShade .fx → SPIR-V + reflection (`refrakt_fx` lib) |
| `latency/` | latency | fps limiter + VK_NV_low_latency2 sleep (`refrakt_latency` lib) |
| `daemon/` | depthd | `refraktd` native depth model runner |
| `cli/` | cli | `refrakt` command + completions + install |
| `gui/` | gui | `refrakt-panel` Home-key quick settings app |
| `ml/` | ml | python dataset/training tools |

Each module has its own `meson.build` and is added to the root with
`subdir()` guarded by a meson option (`-D<module>=enabled|disabled|auto`).
A module that fails to build must not break the others.

## Core types (`include/refrakt/*.h`)

```cpp
enum class Stage : uint8_t { Analysis, Scene, Neural, Temporal, FinalLook };

struct ImageRef {            // an image valid for this frame only
  VkImage image; VkImageView view; VkFormat format;
  VkExtent2D extent; VkImageLayout layout;   // layout on entry and expected on exit
};

struct FrameContext {
  VkDevice device; VkPhysicalDevice phys;
  const struct DeviceDispatch* vk;      // function table owned by layer (layer/dispatch.h)
  VkCommandBuffer cmd;                  // recording, compute-capable queue
  uint32_t queueFamily;
  uint64_t frameIndex; double timeSeconds; double deltaSeconds;
  ImageRef color;                       // the frame being processed, read/write (GENERAL layout)
  ImageRef colorPrev;                   // previous final input frame (unprocessed), may be null image
  class ProviderSet* providers;         // lookup by name, see below
  class ResourcePool* pool;             // transient images/buffers keyed by (owner, name, extent, format)
  class ShaderCache* shaders;           // compute pipeline creation from SPIR-V words
  float jitter[2]; uint32_t jitterPhases; // injector: sub-pixel offset (px, content shift, +x right,
                                        // +y down) this frame was rendered with: refrakt's own viewport
                                        // jitter, or the jitter the game / a mod put into its projection
                                        // (detected, jitter_logic.h); 0 = none. "motion" is unjittered
                                        // then (temporal effects resolve it)
  const CameraInfo* camera;             // engine camera (refrakt/camera.h), nullptr/!valid = unknown
  VkBuffer cameraBuffer; VkDeviceSize cameraOffset; // this frame's camera uniform block (set by the chain)
};

struct ParamDesc { std::string name; enum Type{Float,Int,Bool,Color} type;
                   float def, min, max; std::string label; };

struct EffectInfo {
  std::string name;  Stage stage;
  std::vector<std::string> needs;       // provider names: "depth","motion","hud_mask","scene_cut","history"
  std::vector<std::string> before, after; // other effect names (ordering hints)
  float resolutionScale = 1.0f;         // <1 = runs low-res, integrator handles guided upsample later
  std::vector<ParamDesc> params;
};

class Effect {                           // one instance per swapchain
 public:
  virtual ~Effect() = default;
  virtual const EffectInfo& info() const = 0;
  virtual bool init(FrameContext&) = 0;  // create pipelines; false = disabled
  virtual void setParam(std::string_view, float) = 0;
  virtual void record(FrameContext&) = 0; // record dispatches that modify ctx.color
  virtual void resize(VkExtent2D) {}
  virtual bool setScaleFactor(float) { return false; }
  virtual bool ready() { return true; }   // false while building on a worker thread
};

class Provider {                         // computed once per frame before effects
 public:
  virtual ~Provider() = default;
  virtual std::string_view name() const = 0;   // "motion", "depth", "hud_mask", "scene_cut"
  virtual bool init(FrameContext&) = 0;
  virtual void record(FrameContext&) = 0;
  virtual const ImageRef* output() const = 0;  // motion: RG16F px offsets to previous frame,
                                               //   + confidence in a 2nd image via output2()
                                               // depth: R16F inverse depth, 0..1 affine
                                               // hud_mask: R8 full res, soft weight 0..1 (1 = static
                                               //   overlay, rim pixels feathered; no dilation)
  virtual const ImageRef* output2() const { return nullptr; }
  virtual float scalar() const { return 0; }   // scene_cut: 1 on cut frames
                                               // motion: MotionSource of the current output
                                               //   (0 unknown, 1 compute, 2 nvof one frame late,
                                               //    3 nvof same-frame, 4 engine reprojection);
                                               //   motionSourceOf() in refrakt/provider.h
                                               // depth: DepthSource (0 none, 1 AI model,
                                               //   2 engine, 3 model mapped to engine scale);
                                               //   depthSourceOf() (plain model provider = 1)
};
// Engine-backed providers (setEngineBacked/engineBacked, injector "depth" and
// engine-reproject "motion"): [depth] enabled / [motion] enabled only gate the
// estimated fallback inside them, never the provider. stats.json reports the
// live sources as "depth_source" (none|model|engine|model-calibrated) and
// "motion_source" (none|compute|nvof|nvof-same-frame|engine|unknown).

// Registry: modules register factories at static-init time.
void registerEffect(std::string name, std::function<std::unique_ptr<Effect>()>);
void registerProvider(std::string name, std::function<std::unique_ptr<Provider>()>);
```

**Async build.** A chain change never blocks the present path: the Chain
creates the new effects on a worker thread (constructors: a ReShade `.fx`
effect runs its front-end compile there), calls `init()` on the present
thread (it must not wait; `.fx` effects start their pipeline build on their own
thread and return), and keeps recording the previous chain (or passes frames
through when there is none) until every new effect's `ready()` is true; then it
swaps in one frame. Effects that later rebuild themselves (`.fx` on resize,
colour space or `[fx]` define changes) pass the frame through meanwhile.
Pipelines go through the shared `ShaderCache::vkCache()` (thread-safe; `.fx`
builds call `markDirty()` + `save()` so a slow first build is cached on disk).
`REFRAKT_SYNC_BUILD=1` restores the blocking build (offline tools).
Effects whose `needs` contain `depth` are skipped while the depth provider has
no image (no refraktd yet, no depth provider), logged after ~120 frames and
again when depth arrives.

Shader-only effects (most of `shaders/effects/`) don't write C++: they ship a
`.comp` plus an entry in `effects.json` and core's `GenericComputeEffect` runs them.

`effects.json` entry:
```json
{ "name": "sharpen", "stage": "FinalLook", "shader": "sharpen.comp",
  "needs": [], "before": [], "after": ["taa"], "resolutionScale": 1.0,
  "workgroup": [8, 8], "params": [{"name":"strength","type":"Float","def":0.5,"min":0,"max":2,"label":"Strength"}] }
```
Optional keys (docs/depth-effects.md): `"minScale"` (governor may lower the
resolution down to resolutionScale x minScale), `"importance"` (governor drops
lower first; >= 100 never), `"upsample"` (`delta` | `ratio` | `replace` when
running below full res), `"bindings"` (rebind uDepth/uMotion/uHudMask/uSource to
another provider image, e.g. `{"uMotion": "motion.2"}`), `"optionalNeeds"` (providers requested only while a parameter is on, never flagged, e.g. dof `{"hud_mask": "respect_hud"}`; `EffectInfo::optionalNeeds`). Effects implement
`Effect::setScaleFactor(float)` to be scalable by the governor.

Generic compute shader interface (GLSL, `#version 460`):
- `layout(set=0,binding=0, rgba16f) uniform image2D uColor;` read/write, the frame
  (core copies swapchain ↔ an RGBA16F working image, so shaders never care about the swapchain format). Encoding = `FrameContext::workingSpace`, spec constant 100: SDR swapchains display-referred 0..1, sRGB-encoded as presented; HDR swapchains (HDR10 PQ, scRGB) linear scRGB, 1.0 = 80 nits, values > 1. Effects must not assume 0..1: use `refrakt_common.glsl` `rfx_to_linear`/`rfx_from_linear` (light maths, 1 = paper white 203 nits, HDR up to `rfx_peak()`), `rfx_to_display`/`rfx_from_display` (perceptual maths, paper white = 1) and `rfx_store` (clamps to the space's range). C++ effects pass `fx::WorkingSpaceSpec`. Both copy paths convert HDR10: compute copy shaders in the layer, CoreDirect via `FrameContext::colorEncoding = Pq2020` (core/hdr_pass.cpp). The layer only sees HDR when it is above gamescope's WSI layer, which the implicit manifest (installed or `VK_ADD_IMPLICIT_LAYER_PATH`) gives; enabled via `VK_INSTANCE_LAYERS` it is below, logs a warning, and `REFRAKT_HDR_COLORSPACE=hdr10|scrgb` tells it what to assume (layer/src/layer_order.h).
`FrameContext::apiVersion` = effective Vulkan version (app instance vs device, 0 = unknown): effects with SPIR-V 1.3+ must check it (`accumulate` falls back to `taa` below 1.1 or without subgroup ops).
- `layout(set=0,binding=1) uniform sampler2D uColorPrev;`
- `layout(set=0,binding=2) uniform sampler2D uDepth;` (R = inverse depth; 0 if no provider)
- `layout(set=0,binding=3) uniform sampler2D uMotion;` (RG = px offset to previous frame)
- `layout(set=0,binding=4) uniform sampler2D uHudMask;`
- `layout(set=0,binding=5) uniform sampler2D uSource;` (unmodified input of this frame, for split view)
- `layout(set=0,binding=7, std140) uniform RfxCamera {...} uCam;` camera uniforms (below; include
  `include/refrakt_camera.glsl`; shaders that do not include it ignore the binding).
- `layout(push_constant) uniform PC { vec2 size; vec2 invSize; float time; uint frame; float p[16]; } pc;` — `p[i]` = params in declared order (88 bytes; up to 16 params per shader-only effect, `kMaxGenericParams`).
Missing providers are bound to a 1x1 black dummy.

## Camera uniforms (`include/refrakt/camera.h`, `shaders/effects/include/refrakt_camera.glsl`)

Idea adapted from Photon (github.com/MiyaSHs/photon, MIT-0): its screen passes get the inverse
view-projection, the eye and the previous frame's matrix. When the injector knows the game's camera
(engine camera scan, `REFRAKT_CAMERA` / Source profile, docs/injector.md "Engine camera") it fills a
`CameraInfo` per present and sets `FrameContext::camera`; `Chain::recordFrame` packs it into a
host-visible ring (`publishCameraUbo`, `kCameraUboStride` 768 B per frame slot) and every generic
effect gets it at set 0 binding 7 (C++ effects read `ctx.camera` / `ctx.cameraBuffer` themselves).

```cpp
struct CameraInfo {                 // pure data, filled by the layer (inj::frameCamera)
  bool valid, prevValid, depthValid;
  CameraEngine engine;              // Unknown | Source | Unreal | RedEngine | Unity
  std::array<float,16> viewProj, prevViewProj;   // clip from world, row-major
  float worldUp[3]; float unitsPerMeter;          // engineWorldFrame(): Source +z, 52.49 units/m
  float depthScale, depthBias;      // device z = depthScale * depth.r + depthBias
};
CameraDerived deriveCamera(const Mat4f& viewProj);  // view/proj/inverses, eye, axes, near/far, reversed-Z, fov
CameraUbo packCameraUbo(const CameraInfo*, uint64_t frame, const float jitter[2]);  // std140, 544 B
```

GLSL block (std140, matrices column-major so `M * v` works):
`mat4 viewProj, invViewProj, view, invView, proj, invProj, prevViewProj; vec4 eye (xyz, w units per
metre), up (unit world up), forward (view forward), nearFar (near, far or 0 = infinite, 1 = reversed-Z,
vertical fov rad), depthDecode (device z = x * depth.r + y; zw jitter px); uvec4 flags (x bits:
1 valid, 2 prev valid, 4 depth decode valid, 8 world up known; y frame; z engine; w layout version 1)`.

- **Conventions** (refrakt clip space = what Source gives): `ndc = (2u - 1, 1 - 2v, device z)` with
  u, v the frame's 0..1 coordinates (top-left origin), device z as stored in the game's depth buffer,
  `clip.w` = view depth; view space x right, y up, z forward, world units. A future engine with another
  convention converts in the layer.
- **Validity**: flags 0 (identity matrices) in post mode, for unknown games, and for every frame whose
  engine depth was not resolved with a camera in the same present (the camera stamped on that depth,
  same condition as engine-reproject). `depthValid` only when the depth provider is that engine depth
  (`inv = disp * scale` from `depth_resolve`, not flipped); `prevValid` when the previous present had
  a camera too (else prevViewProj = viewProj). **Effects must fall back** to their depth-only maths
  when `rfx_cam_valid()` / `rfx_cam_world()` is false.
- GLSL helpers: `rfx_cam_valid()`, `rfx_cam_world()` (camera + depth decode + world up),
  `rfx_cam_device_z(inv)`, `rfx_cam_is_far(z)`, `rfx_cam_world_pos(uv, inv)`, `rfx_cam_world_pos_z(uv, z)`,
  `rfx_cam_ray(uv)`, `rfx_cam_prev_uv(world, uv)`.
- Precision: the depth provider is R16F, so far world positions are coarse (fine for fog; not for
  reprojection, which keeps using the raw z in engine-reproject).
- Consumers: `fog_depth` height fog (`height_fog`, `fog_height` m, `height_falloff` m). Tests:
  `core/tests/test_camera.cpp` (decomposition, std140 offsets, packing, GLSL-side reconstruction);
  offline `refrakt-ss-eval --camera FILE` (16 floats viewproj + decode A B).

## Injector pre-UI grab (`layer/src/injector.h`, `inj_logic.h`, `layer/shaders/hud_split.comp`)

Injector mode only. The injector finds the scene/UI boundary while the game records; the swapchain
side snapshots, validates and composites. Engine profiles (shader recognition, pre-tonemap grab,
jitter) build on these entry points; details and tuning in docs/injector.md "Pre-UI colour grab".

```cpp
namespace inj {
constexpr uint32_t kPreRing = 3;                  // snapshot images, written round-robin per present
struct PreUiFrame { int slot = -1; int k = -1; bool use = false; bool hard = false; };
bool preUiEnabled(DeviceData*);                   // REFRAKT_PREUI (default on)
void preUiSetTargets(DeviceData*, VkFormat, VkExtent2D, const VkImage* imgs);  // swapchain side owns
                                                  // kPreRing images (TRANSFER_DST|SRC, STORAGE); nullptr stops
PreUiFrame preUiFrame(DeviceData*);               // this present: snapshot slot (-1 none), boundary k,
                                                  // use = tracker locked and no recent bad frame
void preUiFeedback(DeviceData*, int k, double hudShare);  // after the frame fence: share of pixels
                                                  // with UI alpha > 0.03 (GPU count)
std::string preUiStatus(DeviceData*);
}
// inj_logic.h (pure, unit-tested): preUiCompatible(image, swapchain fmt), classifyPreDraw(...)
// -> PreDraw::{Other, Scene, Candidate}, PreUiTracker (feed/miss/target/locked/use), preUiAlphaMin.
```

- **Scene draw**: into the main depth with depth test on. **Candidate**: a later draw into the UI image
  (the swapchain-matching image with the most draws after the scene in earlier frames; size, format or
  its UNORM/SRGB twin; until known the scene's own target). Boundary k = snapshot right before the k-th candidate (dynamic rendering split).
  An engine profile that recognises the UI or the tonemap pass can replace `classifyPreDraw` /
  pick k directly; the validation and composite stay the same.
- **Contract for effects**: when `use` is set, `FrameContext::color`/`source` hold the clean scene S'
  (pre-UI snapshot through the fitted global tone LUT); the HUD is composited back after the whole
  chain as `F + (1 - a)(fx(S') - S')`, so effects never touch HUD pixels and need no hud_mask. When
  not set (searching, unsure, render-pass-object games), effects see the final frame and the
  hud_mask provider is the fallback.
- Recorder: a locked grab adds `fNNNNNN.preui.raw` (`"preui"` in frames.jsonl).

### Engine profiles (`layer/src/engine_profile.h`, `engine_rules.cpp`; docs/engine-profiles.md)

```cpp
namespace eng {
enum class Engine { Unknown, Source, Unreal, RedEngine, Unity };
Engine detectEngine(const EngineHints&);          // process / app / engine name / exe path
SpvInfo analyseSpirv(const uint32_t*, size_t);    // hash (FNV-1a 64) + structure
enum class Role : uint32_t { None = 0, ScenePost = 1, Tonemap = 2, UiStart = 4 };  // bit mask
uint32_t matchRoles(const std::vector<ShaderRule>&, Engine, const SpvInfo&);
std::vector<ShaderRule> builtinRules();           // + parseRules(text) for user rules
struct BoundaryState;                             // per frame, carried across command buffers
int boundaryIndex(BoundaryState&, Role, bool uiRule, bool postAfterSmall);  // -1 = not a boundary
void noteTarget(BoundaryState&, w, h, uiW, uiH);  // downscaled target seen (bloom) for postAfterSmall
}
```

- The profile only moves the pre-UI boundary (where S is taken); `PreUiFrame`, validation, tracker
  and composite stay as above. `PreUiFrame::hard` (new): the boundary is a finished-scene marker
  (post rule / recognised UI start), so the composite uses a hard UI mask (`a > 0.03` -> game pixel)
  instead of the gained alpha; set for Source, `REFRAKT_PREUI_HARD=1` for any engine.
- Markers: "end of 3D scene" = first scene draw after the last `post` (or structural post); "UI start"
  = boundary k 0; "pre-tonemap HDR colour" = role `tonemap` (input image of that draw; exposed to
  effects later as a separate `FrameContext` input, not yet wired, see docs/engine-profiles.md).
- Per profile the tracker gets a share limit and k range (`PreUiTracker::setGoodMax / setMinK /
  setMaxK`: Source 25 %, k 0-4; Unreal 90 %, k exactly 1) and the frame ends at the present blit
  (pass into a swapchain image that is not the UI image) instead of at `vkQueuePresentKHR`.
- A 10-bit UNORM UI image with an 8-bit swapchain is snapshot-compatible (`preUiNeedsBlit`: converting
  blit instead of a copy).
- Env: `REFRAKT_ENGINE`, `REFRAKT_ENGINE_RULES`, `REFRAKT_PREUI_POST_RULE=0|1`, `REFRAKT_PREUI_HARD`,
  `REFRAKT_PREUI_BLIT_END=0|1`, `REFRAKT_PREUI_GOOD_MAX`, `REFRAKT_PREUI_MIN_K`, `REFRAKT_PREUI_MAX_K`,
  `REFRAKT_SHADER_DUMP`, `REFRAKT_SHADER_REPLACE`, `REFRAKT_ENGINE_TRACE(_AT|_FRAMES|_EVERY)` (`%p` in
  the trace path = process id).
- Compute pipelines carry roles too (`vkCreateComputePipelines`); a dispatch of a compute pipeline with
  the `post` role re-arms the boundary like a post draw (engines that tonemap / composite in compute).
  The engine trace logs dispatches as `C` lines.

### G-buffer providers (`normals`, `material`; injector only)

Registered process-wide by the injector; they return no image unless the engine has a known G-buffer
layout and this frame's G-buffer was copied (`REFRAKT_GBUFFER=0` off, `=1` forces the Unreal layout).
Effects ask for them as optional needs (`refrakt_ssr`: `"normals"/"material": "gbuffer"`) and must keep
their depth-derived fallback: a null image, or texels with A = 0, mean "no engine data here".

```cpp
// "normals":  output()  RGBA16F at G-buffer (render) resolution, sample by uv:
//             xyz = view-space unit normal * 0.5 + 0.5, view = x right, y up, z away from the camera
//             (a normal facing the camera has z < 0; refrakt_ssr / GTAO's convention), A = 1 valid.
// "material": output()  RGBA8: R perceptual roughness, G reflectivity weight 0..1 (fades out on rough
//             surfaces), B F0 (luminance reflectance at normal incidence), A = 1 valid.
//             output2() RGBA8: base colour (linear, as stored by the engine), A = 1 valid.
// scalar():   0 none, 2 engine G-buffer (1 is reserved for a depth-derived provider).
```

- Unreal stores world-space normals; the view rotation is not known in injector mode, so it is fitted
  every frame (planar pixels, engine normal vs depth-derived normal, Kabsch on inliers, blended with
  the last frame: `REFRAKT_GBUFFER_ALPHA`, assumed vertical FOV `REFRAKT_GBUFFER_FOV`, default 70 like
  `refrakt_ssr`'s camera).

### Camera jitter policy (`layer/src/jitter_logic.h`, injector; docs/injector.md "Camera jitter")

- `[provider.motion] engine_jitter = auto` (default) | `on` | `off`: refrakt shifts the viewport of
  main-depth, depth-tested draws only while the engine camera is found, the chain has a jitter-aware
  temporal effect (`dlss_dlaa`, `accumulate`; `swapchain.cpp` -> `inj::setTemporalChain`), the game is
  not online (`+connect`) and the game does not jitter itself. `on` drops the chain condition.
- Game jitter detection: the off-centre term of the found camera (`projOffCentreNdc`: dot(r0, r3) /
  |r3|^2, independent of the camera pose) taking >= 4 distinct sub-pixel values in a 32-frame window ->
  detected; then refrakt injects nothing, the camera handed to engine-reproject is unjittered
  (`stripOffCentre`) and the game's offset becomes `FrameContext::jitter` (phases = distinct positions).
- Phases: `jitterPhasesForScale(output / render)` = 8 * scale^2 (8 for DLAA / native-res accumulate);
  `engine_jitter_phases` overrides.
- Status: stats.json `jitter_source` ("refrakt (...)", "game (...)", "none: <why>"), `refrakt status`
  line `jitter`.
- Camera uniforms ("Camera uniforms", binding 7): `viewProj` / `prevViewProj` are the UNJITTERED
  cameras (a detected game off-centre is stripped before the camera is stored), and the frame's
  jitter (refrakt's or the game's, px) is `depthDecode.zw` (= `FrameContext::jitter`). One source for
  both: no parallel jitter mechanism.

### Draw replay (planned; `layer/src/draw_replay.h` is the API stub, nothing records yet)

Shared groundwork for per-object motion vectors (first consumer), sun / lamp shadow maps and volumetric
fog in forward engines (Source): re-issue selected game draws, recorded from the game's command stream,
into refrakt-owned targets with substituted shaders and patched constants. Design adapted from Photon's
`dmirror` (github.com/MiyaSHs/photon, MIT-0); API in the stub header:

- `replay::DrawKey`: identity of a draw across frames (vertex / fragment shader hashes, vertex buffer +
  offset, first / count).
- `replay::RecordedDraw`: the game's pipeline (its vertex input state is reused), vertex / index buffer
  bindings, draw arguments and a host copy of the VS constant block (the same source the camera scan
  reads), per main-depth pass.
- `replay::Recorder`: fed by the injector's draw hooks (main depth only, capped per frame); `frame()` this
  frame's draws, `previous(key)` the same object last frame (model / bone matrices).
- `replay::ReplayPass`: consumer-defined substituted VS / FS, a constant patch callback (cur, prev ->
  constants), target + depth views; `replay(cmd, pass, draws)` re-issues the draws at frame end.

Motion vectors: patch = current constants + the previous frame's model / bone matrices of the same key
(Source: cModel c58+, 3-bone skinning in the VS); the substituted VS outputs both clip positions, the FS
writes (prev - cur) px into an RG16F target where an EQUAL depth test against our depth copy passes.
Open problems: identity of draws from DXVK's streaming (UP) vertex ring, flex / morph deltas, and pipeline
compatibility of substituted shaders with DXVK's vertex input. Until then dynamic pixels get the
`dlss_dlaa` bias mask (`bias_mask`, from the motion confidence) instead of object motion.

## Auto order (core/chain)
1. Sort by `Stage` (enum order).
2. Within a stage, topological sort on `before/after` (edges only between effects present in the chain), ties broken by registry order.
3. `split_view` is always last. Effects whose `needs` contain an unavailable provider are kept but flagged.
4. Cycles → warning, fall back to registry order for that stage.
5. Manual order allowed; `validate()` returns warnings like "sharpen before dlss5 (Neural)".

## Config (`~/.config/refrakt/refrakt.ini`, core parses, hot-reload by mtime 1 s)
```ini
[general]
enabled = true
order = auto            ; or manual
chain = taa, sharpen, vignette
fps_limit = 0
fps_target = 0          ; opt-in: hold N fps by lowering effect quality (core fps_target.h,
                        ; docs/depth-effects.md "Frame-rate target"); 0 = off
low_latency = auto      ; auto (default) | off | limiter | nv_sleep; see latency/README.md
smooth_motion = false   ; read by CLI only
nested_vblank_lead_us = 6000  ; read by CLI only: `refrakt run` sets gamescope_nested_vblank_lead_us
[upscale]               ; read by CLI only (`refrakt run`, docs/upscale.md)
filter = auto           ; auto | fsr | sgsr | nis | linear | nearest | pixel  -> gamescope -F
render_scale = 1        ; output / game resolution: 1 native, 1.5, 2 or "67%" -> gamescope -w/-h
sharpness = auto        ; gamescope --sharpness 0 (max) .. 20; auto = per filter default
[panel]
fps_cap = 60            ; panel only: last "Cap FPS at" value (fps_limit is 0 while Off)
fps_target = 60         ; panel only: last "Hold a frame rate" value (general fps_target is 0 while off)
preset = Natural        ; panel only: the look last chosen (shown as "changed" when edited)
rows = ssao             ; panel only: effects switched off but kept in the list
[effect.sharpen]
strength = 0.6
```
The GUI and CLI only edit this file. The layer only reads it.

`games.ini` (same directory, written by `refrakt games set|add`, read by
`refrakt play` and the panel; never read by the layer): `[game.<profile id>]`
with `mode = overlay|inject`, `preset = <name>`, `gl_backend = auto|native|zink`
(OpenGL games in Inject mode run on Mesa Zink, docs/zink.md), `upscaler = <filter>` and
`render_scale = <S>` (Overlay mode, override `[upscale]`, docs/upscale.md) and, for games added from a
folder, `name`, `command`, `exe`, `api`, `source = custom`.

`refrakt games list --json` default mode is Inject only when the game is not
blocked (compiled blocklist via `refrakt-blockcheck`, Sober, anti-cheat files
anywhere in the install tree: EAC, BattlEye, ACE, Vanguard, nProtect,
XIGNCODE3, FACEIT, mhyprot), the API is known and the anti-cheat scan was
complete; otherwise Overlay, with `inject_note` saying why. Steam apps whose
appinfo.vdf type is tool/application/... are not listed.

`refrakt-fx-check [root] --params fx:<file>:<technique>` prints the effect's
UI uniforms as JSON `[{name, label, type: Float|Int|Bool|Color, default, min,
max}]` (vectors split per component, `Tint.x`); refrakt-panel reads .fx
sliders from it. Values go to `[effect.fx:...]` like any other parameter.

## Runtime files
`$XDG_RUNTIME_DIR/refrakt/` : `layer.log`, `stats.json` (written ≤1 Hz by layer:
fps, present interval p50/p99, GPU ms total and per effect/provider, enabled chain,
warnings, `"governor"` / `"fps_target"` status when on), `session.json` (written by `refrakt run|inject|play` just before
exec: `{id, name, mode, preset, command, started, pid}`; stale when the pid is
gone; the panel shows the current game from it), `control` (optional, later).

## Depth daemon (`refraktd`)
Separate process (CUDA/ONNX can't live in gamescope's process safely).
- Socket `$XDG_RUNTIME_DIR/refrakt/depthd.sock` (unix, SOCK_SEQPACKET).
- Protocol v1: layer sends `HELLO{version,width,height}` + 2 dma-buf fds via SCM_RIGHTS
  (input RGBA8 at model res, output R16F at model res) and 1 sync_file per frame
  `FRAME{id}`; daemon replies `DONE{id, ms}` + sync_file. Fallback v0 without dma-buf:
  POSIX shm `/refrakt-depth` with the same header layout (`daemon/include/depthd_proto.h`, owned by depthd).
- Model: ONNX, default Depth Anything V2 Small (Apache-2.0) downloaded to
  `~/.local/share/refrakt/models/`, never in git. ORT CUDA EP (`ort.preload_dlls()` equivalent: load CUDA libs explicitly), TensorRT EP if available.
- The layer side of this (`providers/depth/` client) is owned by depthd too.
- Models: registry `da2-small` (default), `moge2-vits-normal`, `da3-small` (`refraktd --model NAME`,
  `refrakt-fetch-model NAME`; MoGe-2/DA3 are exported locally by `ml/refrakt_ml/export_zoo.py`).
  I/O contract: `pixel_values` (1,3,H,W) ImageNet-normalised, `predicted_depth` (1,H,W) or (1,1,H,W)
  relative inverse depth. Fixed-size models: refraktd reads H/W from the ONNX input and resamples
  frames to/from it, so the layer may send any size. TensorRT EP (fp16) is used automatically when
  libnvinfer 10 is found (`refrakt-fetch-model --trt-libs`), engines cached in `~/.cache/refrakt/trt/`.
  Dynamic models get one explicit TensorRT shape profile (112..1036 px per side, opt = warm-up size,
  `--size`), so a new frame size never rebuilds the engine. Preparing a new size (and the start-up
  warm-up) runs on a worker thread; frames arriving meanwhile get `DONE{status=RDP_ERR_BUSY}` at once
  and the layer keeps its previous depth. refraktd listens at once on a CUDA EP session; the TensorRT
  session (engine build ~25-70 s the first time, cache load after) is created on a background thread
  and frames switch to it when it is ready ("frames now run on tensorrt-fp16"). Sizes outside the
  TensorRT profile keep running on the CUDA EP session instead of being refused. `--bench` waits for
  the TensorRT session. `refraktd -v` prints per-client ok/busy counts and
  ms every 5 s; the layer logs "depth: N results, frames behind ..." every 5 s.
- refraktd and VRAM pressure / GPU faults (after the 2026-12-09 Xid 31): refraktd keeps
  `REFRAKT_DEPTH_VRAM_RESERVE_MB` (1024) of VRAM free for the rest of the system: it falls back to
  the CPU EP at start, refuses a new frame size (`RDP_ERR_SIZE`) and skips the TensorRT build when
  that reserve would be crossed. The ORT CUDA arena is capped (`REFRAKT_DEPTH_GPU_MEM_MB`, 3072,
  grows by request) and the TensorRT workspace is `REFRAKT_TRT_WORKSPACE_MB` (1024). HELLO layouts
  are validated (bounds, overflow, 16-byte alignment, in/out overlap, memfd size). Every CUDA result
  is checked; a sticky error (MMU fault, failed launch) stops the daemon (exit 3, systemd restarts
  it). The stream is drained before any memory it may touch is freed (client import, size change,
  error paths). SIGTERM/SIGINT/SIGHUP: drain clients, finish a running prepare, cuCtxSynchronize,
  then free buffers -> ORT sessions -> stream -> primary context ("clean shutdown"). Watchdog: a GPU
  call on the socket thread blocked > `REFRAKT_DEPTH_WATCHDOG_S` (20) s, or a teardown > 30 s,
  exits (4 / 5). Stress test: `daemon/tests/stress_depthd.sh BUILD_DIR` (GPU; watches the kernel
  log and stops at the first Xid).
- refraktd leak checks (2026-12-14): `REFRAKT_DEPTH_FAULT=sticky@N|hang@N|oom@N|import@N` mocks CUDA
  failures from the N-th frame (cuda_api.h; never a real GPU fault): sticky -> exit 3, hang -> watchdog
  exit 4, oom/import -> the error paths with no fd/VRAM left behind. `tools/leak-soak/refraktd_faults.sh`
  runs every case; `tools/leak-soak/refraktd_soak.sh traffic|switch|crash` are the long soaks (private
  daemon with `--no-dlss5-agent`, own socket; crash = transient systemd unit with Restart=on-failure)
  sampled by `tools/leak-soak/sample.py` (RSS, fds, threads, VRAM per PID), plotted by `plot.py`.
  refraktd.service has `TimeoutStopSec=45` (teardown watchdog is 30 s). The CUDA module is unloaded
  before the primary context is released; refraktd never fork()s while holding a CUDA context
  (no `system()`). Test instances must pass `--no-dlss5-agent` (the agent manages the user's helper).
- Device loss in the layer / gamescope hook (2026-12-14): on VK_ERROR_DEVICE_LOST or a fatal
  submit/fence error the layer (`releaseLostDevice`, post mode) and the hook (`releaseFailed`, after
  inFlight + 2 more composites) release everything refrakt owns on that device: chain, providers (the
  depth client socket closes, so refraktd frees its CUDA import of our memory; NVOF state), resource
  pools, work images, shader cache (layer); the app / gamescope keeps running unprocessed. Test-only
  env (`include/refrakt/fault.h`): `REFRAKT_FAULT_DEVICE_LOST=N` (the Nth processed present/composite
  sees a mocked VK_ERROR_DEVICE_LOST, nothing is submitted), `REFRAKT_FAULT_KEEP=1` (old keep-all
  behaviour, for comparisons), `REFRAKT_LSAN_CHECK_S=N` (hook: periodic recoverable LeakSanitizer
  check, gamescope `_exit`s), `REFRAKT_OBJCOUNT_FILE` (tools/leak-soak objcount layer CSV). Injector
  mode still releases only at vkDestroyDevice.
- Depth temporal filter (layer + gamescope hook, ON by default): `[depth] temporal = on|off|0..0.95`
  (max history weight, default 0.85; env `REFRAKT_DEPTH_TEMPORAL`). Runs at model resolution once per
  new refraktd result (3 small dispatches, +0.02 ms at 4K): reprojects the previous filtered depth with
  the `motion` provider when live, solves a robust per-result affine (scale/shift in inverse depth) of
  the new prediction onto the history over stable pixels, blends with per-pixel confidence (sample
  count, colour and depth agreement, motion confidence) and resets on disocclusion and scene cuts.
  NumPy reference + flicker measurements: `tools/depth-flicker/` (`flicker.py`, `temporal_ref.py`).
- Adaptive-rate AI depth (layer + gamescope hook): `[depth] rate_hz = 60` (target refraktd inference
  rate; `0` / `off` / `every` = one request per frame; env `REFRAKT_DEPTH_RATE_HZ` wins). Needs the
  temporal filter and a live `motion` provider, otherwise every frame is requested as before. Between
  results the provider warps the last filtered result (the keyframe: history depth + its colour) to
  the current frame with one sample through an accumulated offset field (`depth_warp.comp`, model
  res), so repeated warps neither blur nor drift. Disoccluded pixels (colour disagrees with the
  keyframe, low motion confidence, source off screen) get sample count 0. Across a depth edge they
  are also filled from the farthest nearby keyframe depth (a background-biased fill). The upsample
  turns that into uncertainty in `depth.2` R (x up to 0.9), so effects fade there, and the next filter
  pass treats those pixels as new. Early refresh triggers (checked against GPU statistics read back
  ~16 frames late; at most one request in flight): scene cut, holes > `rate_holes` (0.04 of pixels),
  mean motion confidence < `rate_min_conf` (0.4), mean |mv| > `rate_fast` (0.008 of the width per
  frame). The schedule keeps its phase when on time and restarts after an early refresh. Log:
  `depth: rate ...` every `REFRAKT_DEPTH_STAT_SECS` (5) s with fps, inferences/s, warped frames,
  request reasons, refraktd ms/s, mean holes / confidence / motion. Pure logic +
  unit tests: `providers/depth/depth_rate_logic.h`, `test_depth_temporal`. Harness:
  `tools/depth-flicker/rate_eval.py` + `refrakt-motion-eval --depth`.
- AI depth latency catch-up (layer + gamescope hook, ON by default): `[depth] catchup = on|off` (env
  `REFRAKT_DEPTH_CATCHUP=0|1`). refraktd answers 1-2 frames after the frame it was given, so during motion
  the depth (and AO/fog/DOF halos) trailed the picture (measured 0.4 frame, ~5 px at 12 px/frame). While
  a request is in flight the provider accumulates, with the `motion` provider, the offset from each
  frame back to the request's frame (`depth_catchup.comp`, model res, one tiny dispatch per frame and
  slot); when the result arrives it and its guide colour are resampled to the current frame before the
  temporal filter. Without a live `motion` provider (or after 8 frames) nothing changes. Log: the
  `depth: rate ...` line counts caught-up results.
- Depth refine (layer + gamescope hook, ON by default): `[depth] refine = on|off|0..1` (strength,
  default 1; env `REFRAKT_DEPTH_REFINE`). Part of the upsample to working res: near a depth
  discontinuity of the model output each pixel is classified fore-/background by colour similarity to
  the near/far layer colours of the 4x4 low-res footprint, so silhouettes snap to colour edges (wires,
  poles, lamp cords stay thin instead of a soft glow). The downscale writes sub-texel colour detail
  into the guide's alpha (refraktd ignores it).
  Edge snapping v2, `[depth] edge_radius = auto|off|0..6` (model texels, default auto = 2; env
  `REFRAKT_DEPTH_EDGE_RADIUS`): every model ramps a silhouette over ~2 model texels 10-90 % (p90 ~4,
  long tail on the near side), wider than the footprint's inner taps, so the footprint's extremes
  sat mid-ramp and the snap landed on mid depth (the "green outline" between figure and background
  in turbo). A model-res pass (`depth_nearfar.comp`, RG16F max/min over a (2r+1)^2 window) gives the
  near / far layer depths (each capped at 1x the footprint spread past the footprint's own max / min,
  so a third layer farther out in the window is not pulled in). The step is hard: a mixed
  (antialiased) edge colour takes one layer outright; where colour does not separate the layers the
  step goes to the model's 50 % crossing, unless window spread >= 2-3x the footprint spread (smooth
  slope, keeps the upsample). A depth edge must be a step for AO / parallax; colour antialiasing is
  alpha's job, not depth's. `off`/0 = the v1 shader, bit-identical. Measurements:
  `tools/depth-flicker/edge_snap.py` (ramp width, post-mode intermediate share / edge position /
  parallax rubber sheet / AO halo / thin parts on synth-maps, synth-posed, GMod hero-test).
- `depth.2` (estimated depth only): RG16F, working res. R = per-pixel UNCERTAINTY 0..1, 0 = reliable.
  G = 1 / scene far/near estimate (same value everywhere; 0 = far content in view or unknown): refraktd
  sends `rdp_done.far_ratio` = raw 98th/2nd percentile ratio of the model output when the 2nd percentile
  is clearly above 0 (interiors; old daemons send 0 in that formerly padding field), the provider
  smooths it (alpha 0.1 per result, reset on scene cuts). `fog_depth` uses it as its scene scale
  (halved: the estimate runs ~2x the real ratio on dataset interiors) so rooms do not haze like canyons.
  High where the near/far decision is ambiguous, in sub-texel detail (fence mesh, wires, foliage the
  model cannot resolve) and mildly in textureless areas. Uncertainty, not confidence, so a missing map
  (black dummy, engine depth) reads as reliable. Consumers: `refrakt_gtao` fades AO by it
  (`confidence` param, default 1); `fog_depth` (effects.json rebinds `uSource` to `depth.2`) takes the
  farthest depth of a ~2 model-texel neighbourhood there, so fog does not smear through thin gaps.
  The GTAO half-res prefilter fetches 2x2 and keeps the farthest depth when they disagree by > 5 %.
  NumPy mirror + edge measurements: `tools/depth-flicker/refine_ref.py`, `edges.py`.
- Legacy depth temporal smoothing (full-res EMA, off by default): `[depth] smooth = 0..0.95` (history
  weight), `smooth_reject = 0.1`; env `REFRAKT_DEPTH_SMOOTH`. Reprojects with the `motion` provider
  when it is live (ProviderSet records `scene_cut`, `motion` before other providers).

## Motion provider <-> layer (`providers/motion/include/refrakt/motion/motion_layer.h`)
Device patch + `onDeviceCreated`/`onDeviceDestroyed` as before. Per frame the layer calls
`motion::beginFrame(dev, splitAvailable)` before `Chain::recordFrame` (splitAvailable = compute
copy path, one swapchain in the present: copy-in is recorded in a separate pre command buffer and
nothing in the main command buffer changes `ctx.color` before the providers). After recording:
`collectSubmitSync(dev, s)`; non-empty `s.preCommandBuffers` = same-frame NVOF: submit
`[pre cmd, s.preCommandBuffers]` (app waits + `s.preWait*`, signals `s.preSignal*`), then
`afterPreSubmit(dev, ok, s)` (submits the OF job, appends its wait to `s.wait*`), then the main
submit (`s.wait*`, `s.signal*`), then `afterSubmit(dev, ok)`. Without the split NVOF motion is one
frame late. `queryStatus(dev, MotionStatus&)` reports what runs (backend, grid, perf, same-frame).
Env switches: providers/motion/README.md.

`taa` / `stabilize` sample the `depth` provider when it is live (not in `needs`, so they never
start it) and dilate the motion at depth edges (nearest depth in 3x3, FSR2 style); param
`depth_dilate`, env `REFRAKT_TEMPORAL_DEPTH_DILATE=0|1`.
`taa` picks its motion profile per frame from the motion source: engine motion (4) uses the
exact profile (`history_weight 0.6`, `sharpen_strength 0.5`, `velocity_falloff 0`, `motion_refine off`),
everything else the estimated-motion defaults; values set in the ini always win. Numbers:
docs/motion-results.md.

## Gamescope hook: composite only with effects (`gshook/`, patch 0012)
Optional export `int refrakt_gs_wants_composite(void)` (include/refrakt/gamescope_hook.h): gamescope
(patch 0012) calls it once per frame before deciding whether to composite. The hook polls the
config and returns 0 while refrakt has no effect to run (`enabled = false`, empty chain or only
`passthrough`); gamescope then skips `vulkan_composite()` and passes the game's buffer on like stock
gamescope. A hook without the export keeps the old forced composition (`refrakt_hook_bypass=0`
in gamescope forces it too). `refrakt run` no longer passes `--force-composition`.

## Gamescope hook: ReShade .fx in post mode (`gshook/`)
gamescope's composite queue is compute-only on NVIDIA; .fx passes (render passes, draws, blits) on
it fault the GPU (Xid 13). With gamescope patch 0010 (same ABI as the optical-flow work, nothing
.fx-specific in gamescope): `refrakt_gs_patch_device()` adds one hook-owned queue on the graphics
family (after the motion device patch; `REFRAKT_GS_FX_QUEUE=0` = not added). When the configured
chain has an `fx:` effect, the frame has the 0010 sync fields and the game layer is imported: the
hook records copy-in (ownership acquire/release of the game layer) + the whole chain in its own
command buffer on that queue (`ctx.graphicsQueue = true`, `ctx.queueFamily` = graphics family),
submits it waiting on the layer's acquire point (+ motion's main waits/signals; motion's
`afterSubmit` follows that submit), and appends its timeline point to `RefraktGsSync` waits;
gamescope's composite buffer keeps only copy-out. Work images are CONCURRENT across both
families. Switching between modes rebuilds chain/providers/pool (old ones destroyed after the
frames in flight). Without 0010: .fx is skipped with a warning (chain still runs).

## Latency (`latency/`)
`class FrameLimiter { void setTarget(double fps); void waitBeforePresent(); }` — high-res
sleep + spin, measures and logs. `class NvLowLatency { bool init(device, dispatch);
void sleep(swapchain); }` using VK_NV_low_latency2 (layer adds the extension in
vkCreateDevice when available). Both are called by the layer in `vkQueuePresentKHR`.

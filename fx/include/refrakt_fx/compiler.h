// SPDX-License-Identifier: MIT-0
// ReShade FX -> SPIR-V compiler front end and reflection helpers.
// No Vulkan or core dependency: usable from tests and tools.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace reshadefx::effect { struct effect_module; struct texture_desc; }

namespace refrakt::fx {

struct CompileOptions {
  uint32_t width = 1920, height = 1080;            // BUFFER_WIDTH / BUFFER_HEIGHT
  uint32_t colorBitDepth = 8;                       // BUFFER_COLOR_BIT_DEPTH
  // BUFFER_COLOR_SPACE as ReShade defines it: 1 = sRGB (SDR), 2 = scRGB
  // (linear, what refrakt's working image holds for HDR swapchains),
  // 3 = HDR10 ST2084, 4 = HDR10 HLG.
  uint32_t colorSpace = 1;
  std::vector<std::filesystem::path> includePaths;  // searched after the file's own directory
  std::map<std::string, std::string> defines;       // extra/override preprocessor macros
  bool debugInfo = false;
  bool flipVertY = true;                            // D3D-style clip space -> Vulkan
  // SPIR-V version of the emitted modules (0x10000 = 1.0 ... 0x10300 = 1.3).
  // 0 = the lowest version the module allows (1.0 unless it uses newer
  // features), so the shaders also load on Vulkan 1.0 devices. A fixed value
  // is used as is; compiling fails if a module needs a newer version.
  uint32_t spirvVersion = 0;
};

// Lowest SPIR-V version (0x10000 = 1.0) a module's instructions need. Only
// knows the features reshadefx can emit (1.1-1.3 opcodes, the StorageBuffer
// storage class, GroupNonUniform capabilities); anything else counts as 1.0.
uint32_t spirvMinVersion(const std::vector<uint32_t>& words);
// Rewrites the header version word. false if `version` is below spirvMinVersion()
// or above 1.3 (1.4+ changes the entry point interface rules).
bool setSpirvVersion(std::vector<uint32_t>& words, uint32_t version);
// "1.0" .. "1.3" -> 0x10000 .. 0x10300, "auto" / "" -> 0; nullopt if malformed.
std::optional<uint32_t> parseSpirvVersion(std::string_view s);

// Default ReShade-compatible macros (BUFFER_*, RESHADE_DEPTH_INPUT_*, __RESHADE__ ...).
std::map<std::string, std::string> standardDefines(const CompileOptions&);

struct CompiledEffect {
  std::unique_ptr<reshadefx::effect::effect_module> module;  // reflection
  // SPIR-V words for every entry point referenced by a technique pass.
  std::map<std::string, std::vector<uint32_t>> spirv;
  std::string log;                                           // warnings (and errors on failure)
  std::vector<std::filesystem::path> includedFiles;

  CompiledEffect();
  ~CompiledEffect();
  CompiledEffect(CompiledEffect&&) noexcept;
  CompiledEffect& operator=(CompiledEffect&&) noexcept;
};

// Compile a file. Returns nullopt on error; *errors receives preprocessor/parser output.
std::optional<CompiledEffect> compileFile(const std::filesystem::path& file,
                                          const CompileOptions& opts, std::string* errors = nullptr);
// Compile source text (virtual path used for diagnostics and relative #include).
std::optional<CompiledEffect> compileSource(std::string source, const std::filesystem::path& virtualPath,
                                            const CompileOptions& opts, std::string* errors = nullptr);

// ---- depth ------------------------------------------------------------------
// How the effect's ReShade.fxh (and qUINT_common.fxh etc.) decodes
// ReShade::DepthBuffer: the RESHADE_DEPTH_* macros the effect is compiled with.
// refrakt has no game depth buffer to pass through: it has a normalized linear
// depth (0 = near .. 1 = far) from the depth provider and *encodes* it so that
// the effect's own decode (GetLinearizedDepth) yields that linear depth back,
// whatever the preset sets (reversed, logarithmic, upside down, scaled, ...).
struct DepthEncoding {
  bool upsideDown = false, reversed = false, logarithmic = false, mirrored = false;
  float multiplier = 1.0f, farPlane = 1000.0f;
  float xScale = 1.0f, yScale = 1.0f;
  float xOffset = 0.0f, yOffset = 0.0f;            // RESHADE_DEPTH_INPUT_X/Y_OFFSET
  float xPixelOffset = 0.0f, yPixelOffset = 0.0f;  // RESHADE_DEPTH_INPUT_X/Y_PIXEL_OFFSET
  // Not a ReShade macro: [fx] depth_ratio, the shape of refrakt's linear depth
  // (see helperEffectSource). 0 = 1 - inverse depth.
  float viewRatio = 0.0f;
};
// From the effective macro set (standardDefines() + overrides). Unparsable values keep the default.
DepthEncoding depthEncodingFromDefines(const std::map<std::string, std::string>& defines);
// Raw DepthBuffer value whose ReShade.fxh decode is `linear` (0..1).
float encodeReShadeDepth(float linear, const DepthEncoding&);
// ReShade.fxh GetLinearizedDepth() value math (no texcoord part), for tests.
float decodeReShadeDepth(float raw, const DepthEncoding&);
// For the DepthBuffer texel at `uv`, the screen position whose depth it must
// hold (inverse of ReShade.fxh's texcoord transform). false = outside the screen.
bool depthSourceUv(float u, float v, const DepthEncoding&, uint32_t width, uint32_t height, float& su, float& sv);

// Built-in helper effect used by the Vulkan runner: technique "RefraktHelpers" with
// compute passes CopyIn (working image -> backbuffer copy), CopyOut (reverse),
// Depth (provider inverse depth -> ReShade-style raw depth encoded for `enc`) and
// Motion (provider px offsets -> delta-UV motion vectors, see fx_effect.cpp).
// enc.viewRatio ([fx] depth_ratio) picks how linear depth comes from the
// provider's inverse depth before the encoding: <= 1: 1 - inverse depth
// (default); R > 1: view-proportional 1 / (1 + inv * (R - 1)), i.e. the frame
// spans near/far = 1/R..1 as in refrakt_depth.glsl, so effects that rebuild
// positions as uv * depth (CRCGI, LumeniteFX) get the right perspective.
std::string helperEffectSource(const DepthEncoding& enc);
std::string helperEffectSource(float farPlane = 1000.0f, float depthRatio = 0.0f);

// ---- shader discovery ------------------------------------------------------

// ~/.local/share/refrakt/shaders (honours $XDG_DATA_HOME).
std::filesystem::path defaultShaderRoot();
// Permissively licensed shaders shipped with refrakt (effects/third_party,
// installed to <datadir>/refrakt/fx-bundled): $REFRAKT_FX_BUNDLED_DIR, else
// the first existing of $XDG_DATA_HOME/refrakt/fx-bundled,
// /usr/local/share/refrakt/fx-bundled, /usr/share/refrakt/fx-bundled and the
// source tree's effects/third_party (build-tree runs). Empty if none.
std::filesystem::path bundledShaderRoot();

// A shader or texture search path as ReShade.ini writes them: a directory,
// recursive when it ends in "\**" or "/**".
struct SearchPath {
  std::filesystem::path dir;
  bool recursive = true;
  bool operator==(const SearchPath&) const = default;
};
// "a, b/**, C:\x\**" -> entries; '\' becomes '/', "~/" expands to $HOME,
// relative paths are resolved against `base` (if given). Empty items dropped.
std::vector<SearchPath> parseSearchPaths(std::string_view list, const std::filesystem::path& base = {});

struct TechniqueRef {
  std::filesystem::path file;   // absolute
  std::string relFile;          // relative to root, '/' separated
  std::string technique;
  // Spaces, ',' and '%' in the path are %-encoded ("Volumetric%20Fog.fx"):
  // refrakt.ini chain lists are comma/space separated.
  std::string effectName() const { return "fx:" + encodeEffectPath(relFile) + ":" + technique; }
  static std::string encodeEffectPath(std::string_view rel);
};

// Quick textual scan of root/**/*.fx for `technique <name>` (no compilation).
// relFile is lexical (symlinked repos keep their link name). recursive=false: root/*.fx only.
std::vector<TechniqueRef> scanTechniques(const std::filesystem::path& root, bool recursive = true);
// Technique names found in a source string (comments stripped).
std::vector<std::string> findTechniqueNames(std::string_view source);
// Fallback for a file without a lexical technique: techniques of the quoted includes next to
// it (dir), with the file's simple object-like #defines substituted (prod80 LUT packs).
std::vector<std::string> findTechniqueNamesViaIncludes(std::string_view source, const std::filesystem::path& dir);
// Include paths for a shader root: root and every directory below it that holds *.fxh / *.fx.
std::vector<std::filesystem::path> includePathsFor(const std::filesystem::path& root, bool recursive = true);
// Reorders include paths for one effect file: directories sharing the longest
// path prefix with the file come first (its own repo's ReShade.fxh / helpers
// win over another repo's fork), then directories below a "reshade-core"
// component (the official headers from `refrakt fx fetch`), then the rest in
// their original order. compileSource() applies this itself.
std::vector<std::filesystem::path> orderIncludePaths(std::vector<std::filesystem::path> paths,
                                                     const std::filesystem::path& effectFile);
// Parse "fx:<file>:<technique>". The file part may contain ':'; the technique may not.
// %XX escapes in the file part (see TechniqueRef::effectName) are decoded.
bool parseEffectName(std::string_view name, std::string& relFile, std::string& technique);

// ---- image-file textures (`texture T < source = "x.png"; >`) ----------------

// Resolve a texture `source` annotation the way ReShade's texture search paths do:
// the .fx file's directory, <dir>/../Textures, root/Textures, then any file with
// that relative path (or file name) below `root`. nullopt if not found.
// '\\' separators and wrong case are tolerated. `extra` (TextureSearchPaths from
// ReShade.ini / [fx] texture_paths) is searched after the effect's own places.
std::optional<std::filesystem::path> findTextureFile(const std::filesystem::path& root,
                                                     const std::filesystem::path& fxFile,
                                                     std::string_view source,
                                                     const std::vector<SearchPath>& extra = {});

struct TextureData {
  uint32_t width = 0, height = 0, depth = 1;
  uint32_t bytesPerPixel = 4;
  std::vector<uint8_t> bytes;  // tightly packed, slice-major for 3D textures
};

// Stand-in for an image texture that cannot be found, so the effect still
// runs neutrally: an identity LUT for LUT-shaped textures (2D N*N x N strip or
// 3D), white for masks (name or source contains "mask": nothing masked),
// transparent black otherwise. Same layout as loadTextureFile().
void neutralTexture(const reshadefx::effect::texture_desc& want, std::string_view name, std::string_view source,
                    TextureData& out);

// Decode an image (PNG/JPEG/BMP/TGA/PSD/GIF/HDR/PNM via stb_image), resize it
// (bilinear) to the texture's size and convert it to the texture's format.
// 3D textures take a horizontal strip of `depth` slices (width*depth x height),
// like ReShade LUT atlases. Supported formats: r8, rg8, rgba8, r16f, rg16f,
// rgba16f, r32f, rg32f, rgba32f.
bool loadTextureFile(const std::filesystem::path& file, const reshadefx::effect::texture_desc& want,
                     TextureData& out, std::string* error = nullptr);
// Same from memory (encoded image bytes).
bool loadTextureMemory(const uint8_t* data, size_t size, const reshadefx::effect::texture_desc& want,
                       TextureData& out, std::string* error = nullptr);

// ---- input (mouse / keyboard) for `source = "mousepoint"/"key"/...` uniforms ---

// Key codes are Windows virtual-key codes (what ReShade effects use, e.g. 0x20 =
// space); mouse buttons 0 left, 1 right, 2 middle, 3/4 extra.
struct InputState {
  float mouseX = 0, mouseY = 0;  // pixels in the processed image
  float wheelDelta = 0;          // wheel steps since the previous frame (consumed per frame)
  bool keys[256] = {};
  bool mouse[5] = {};
};

// Process-wide input state fed by whoever can see input (layer, injector hooks).
// Thread-safe. Without a feeder everything stays zero / released.
void setInputState(const InputState&);
// Snapshot for a frame: every effect asking for the same frameIndex gets the same
// state; the wheel delta is consumed by the first call of a new frame.
InputState inputState(uint64_t frameIndex);
// Accumulate wheel steps (adds to wheelDelta until the next frame consumes it).
void addMouseWheel(float steps);

// ---- [fx] section of refrakt.ini -------------------------------------------
//   [fx]
//   defines = SMAA_PRESET=2, RESHADE_DEPTH_INPUT_IS_REVERSED=1   ; ReShade-style list
//   MY_MACRO = 3                                                 ; or one key per macro
// Every key except the reserved ones (defines, defines.<file>, shader_dir,
// search_paths, texture_paths, enabled, spirv) becomes a macro, upper-cased
// (the ini parser lower-cases keys); `defines` keeps case.
std::map<std::string, std::string> definesFromFxSection(const std::map<std::string, std::string>& section);
// Per effect file: `defines.<file> = A=1, B=2` (ReShade's per-effect
// PreprocessorDefinitions). Key = the file spec as written after "defines."
// (lower-cased by the ini parser), matched with fileSpecMatches().
std::map<std::string, std::map<std::string, std::string>> fileDefinesFromFxSection(
    const std::map<std::string, std::string>& section);
// Does a file spec ("smaa.fx", "SweetFX/SMAA.fx", "sweetfx\\shaders\\smaa.fx")
// name this effect file (relFile, '/' separated)? Case-insensitive; the spec
// must match the whole relFile or a trailing run of its path components.
bool fileSpecMatches(std::string_view spec, std::string_view relFile);
// "A=1,B=2,C" -> {A:1, B:2, C:1}. Commas inside parentheses are kept.
std::map<std::string, std::string> parseDefineList(std::string_view list);

// ---- uniforms / parameters -------------------------------------------------

enum class BaseType : uint8_t { Float, Int, Uint, Bool };

struct FxParam {                 // one scalar component of a UI uniform
  std::string name;              // "Strength" or "Tint.x"
  std::string label;
  enum Kind { Float, Int, Bool, Color } kind = Float;
  float def = 0, min = 0, max = 1;
  uint32_t offset = 0;           // byte offset inside the uniform block
  BaseType base = BaseType::Float;
};

enum class Source : uint8_t {
  None, Timer, FrameTime, FrameCount, Date, Random, PingPong, OverlayOpen, BufReadyDepth,
  MousePoint, MouseDelta, MouseButton, MouseWheel, Key, Zero, Unsupported
};
enum class InputMode : uint8_t { Held, Press, Toggle };

struct SpecialUniform {
  Source source = Source::None;
  uint32_t offset = 0, components = 1;
  BaseType base = BaseType::Float;
  float min = 0, max = 0, step0 = 0, step1 = 0, smoothing = 0;  // random min/max, pingpong
  float state0 = 0, state1 = 1;                                   // pingpong value / direction
  uint32_t keycode = 0;                                           // key / mousebutton
  InputMode mode = InputMode::Held;
  bool prevDown = false, toggled = false;
  float wheel = 0;                                                // mousewheel accumulator
  bool hasWheelRange = false;
};

struct FrameInputs {
  double timeSeconds = 0, deltaSeconds = 0;
  uint64_t frameIndex = 0;
  bool depthAvailable = false;
  const InputState* input = nullptr;  // nullptr = everything released
};

// CPU-side copy of the effect's global uniform block ($Globals, set 0 binding 0).
class UniformBlock {
 public:
  void build(const reshadefx::effect::effect_module&, const std::string& technique = {});
  const std::vector<FxParam>& params() const { return params_; }
  bool setParam(std::string_view name, float value);
  std::optional<float> getParam(std::string_view name) const;
  void update(const FrameInputs&);               // timers, frame count, random, ...
  const std::vector<uint8_t>& data() const { return data_; }
  size_t size() const { return data_.size(); }
  const std::vector<SpecialUniform>& specials() const { return specials_; }

 private:
  void writeScalar(uint32_t offset, BaseType base, float v);
  std::vector<uint8_t> data_;
  std::vector<FxParam> params_;
  std::vector<SpecialUniform> specials_;
  uint32_t rng_ = 0x12345678u;
  float lastMouseX_ = 0, lastMouseY_ = 0;
  bool haveMouse_ = false;
};

// Annotation helpers on reshadefx annotations.
std::string annotationString(const reshadefx::effect::effect_module&, size_t uniformIndex, std::string_view key);

// Uses DEPTH semantic texture in any pass of the technique?
bool techniqueUsesDepth(const reshadefx::effect::effect_module&, const std::string& technique);

}  // namespace refrakt::fx

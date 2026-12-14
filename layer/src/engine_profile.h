// SPDX-License-Identifier: MIT-0
// Engine profiles for injector mode (pure logic, unit tested without Vulkan devices).
//
// - Engine detection from the process / VkApplicationInfo names (DXVK and vkd3d-proton
//   pass the Windows exe name as pApplicationName) and, as a fallback, from shader
//   fingerprints that only one engine produces.
// - SPIR-V analysis at vkCreateShaderModule / pipeline creation: a content hash plus a
//   structural summary (stage, texture reads, float literals, debug names, size), so one
//   rule can cover every game of an engine (structural) or pin one shader (hash).
// - Shader roles that mark points in the frame for the pre-UI grab and effects:
//   ScenePost  = a post-processing draw that finishes the 3D scene image (bloom /
//                grade / tonemap composite); the UI starts after the last one.
//   Tonemap    = the draw that reads the pre-tonemap (HDR / linear) scene colour.
//   UiStart    = the first UI draw (e.g. UE Slate): the boundary is right before it.
// - Shader replacement (RenoDX-style): a user-supplied SPIR-V file per hash, checked
//   for the same entry points / stages, fail-open (the original is used on any problem).
// No game shader code lives in the repo: rules are hashes and structural patterns only.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace refrakt::layer::eng {

enum class Engine : uint8_t { Unknown, Source, Unreal, RedEngine, Unity };
const char* engineName(Engine e);
Engine engineFromName(std::string_view s);  // "source", "unreal"/"ue", "red"/"redengine", "unity"

struct EngineHints {
  std::string_view process;      // short process name (Wine: the .exe name)
  std::string_view appName;      // VkApplicationInfo::pApplicationName (DXVK/vkd3d: exe name)
  std::string_view engineName;   // VkApplicationInfo::pEngineName ("DXVK", "vkd3d", "UnrealEngine", ...)
  std::string_view exePath;      // /proc/self/exe target or Windows path from the command line
};
// Unknown when nothing matches. Name rules only; shader fingerprints vote later
// (FingerprintVote). REFRAKT_ENGINE overrides in the caller.
Engine detectEngine(const EngineHints& h);

// Structural summary of one SPIR-V module.
struct SpvInfo {
  bool valid = false;
  uint64_t hash = 0;           // FNV-1a 64 over the words (stable across runs: the key for hash rules / replacement)
  uint32_t words = 0;
  uint32_t stages = 0;         // VkShaderStageFlags of all entry points
  std::vector<std::string> entries;  // entry point names
  std::vector<std::string> names;    // OpName / OpMemberName / OpString / OpSource text (capped, for name rules)
  std::vector<float> fconsts;        // distinct 32-bit float literals (sorted, capped)
  uint32_t texReads = 0;       // OpImageSample* / OpImageFetch / OpImageGather / OpImageRead
  uint32_t texWrites = 0;      // OpImageWrite
  uint32_t outputs = 0;        // Output storage class variables (non-builtin decorations not resolved: all)
  uint32_t img3d = 0;          // OpTypeImage Dim3D, sampled (colour-grading LUT reads: UE tonemapper)
  uint32_t storage3d = 0;      // OpTypeImage Dim3D, storage (LUT bakes: UE CombineLUTs compute)
  uint32_t instrs = 0;
  bool kill = false;           // OpKill / OpTerminateInvocation / OpDemoteToHelperInvocation
};
SpvInfo analyseSpirv(const uint32_t* code, size_t words);
uint64_t spirvHash(const uint32_t* code, size_t words);

enum class Role : uint8_t { None = 0, ScenePost = 1, Tonemap = 2, UiStart = 4 };
inline Role operator|(Role a, Role b) { return Role(uint8_t(a) | uint8_t(b)); }
inline bool has(Role set, Role r) { return (uint8_t(set) & uint8_t(r)) != 0; }
std::string roleNames(Role r);  // "post|tonemap", "-" for none

// One recognition rule. Every set criterion must hold; unset ones are ignored.
struct ShaderRule {
  Engine engine = Engine::Unknown;  // Unknown: any engine
  Role role = Role::None;
  std::string name;                 // for logs
  uint32_t stage = 0;               // VkShaderStageFlags the module must contain (0 any)
  std::vector<uint64_t> hashes;     // exact module hashes (empty: structural only)
  std::vector<float> consts;        // float literals that must all be present (relative tol)
  float tol = 1e-4f;
  std::vector<std::string> nameAny; // at least one must be a substring of an entry/debug name
  uint32_t minReads = 0, maxReads = UINT32_MAX;
  uint32_t minWords = 0, maxWords = UINT32_MAX;
  uint32_t minImg3d = 0, minStorage3d = 0;
  bool fingerprint = false;         // a match also votes for `engine` during detection
};
bool ruleMatches(const ShaderRule& r, Engine e, const SpvInfo& s);
// Roles of all rules matching (engine e or engine-independent rules). `why` (optional)
// gets the first matching rule's name.
Role matchRoles(std::span<const ShaderRule> rules, Engine e, const SpvInfo& s, std::string* why = nullptr);

// Built-in rules (hashes / structural patterns only; see docs/engine-profiles.md).
const std::vector<ShaderRule>& builtinRules();
// User rules file (REFRAKT_ENGINE_RULES / ~/.config/refrakt/engine_rules.txt), one rule per line:
//   <engine|any> <post|tonemap|ui> <vs|fs|cs|any> [hash=<hex>,<hex>] [consts=<f>,<f>] [names=<s>,<s>]
//   [reads=<min>-<max>] [words=<min>-<max>] [img3d=<min>] [storage3d=<min>] [tol=<f>] [fingerprint]
// '#' starts a comment. Bad lines are skipped (count in `errors`).
std::vector<ShaderRule> parseRules(std::string_view text, int* errors = nullptr);

// Engine detection from shaders: rules marked `fingerprint` vote; the engine with >= `need`
// distinct matching modules wins (only used while detectEngine said Unknown).
class FingerprintVote {
 public:
  void add(Engine e, uint64_t moduleHash);
  Engine winner(int need = 2) const;

 private:
  struct E { Engine e; uint64_t h; };
  std::vector<E> seen_;
};

// Shader replacement: checks a replacement against the original before it is used
// (SPIR-V magic, word-aligned, same stages and entry point names). Empty string = ok.
std::string replacementProblem(const SpvInfo& original, const uint32_t* code, size_t bytes);

// ---- frame structure: where the UI starts (used by the pre-UI grab) ------------------
// Per command buffer, the draws after the last scene draw. A ScenePost draw re-arms the
// boundary search (the post composite finishes the scene image, so the UI comes after
// it); with a profile that knows its UI shader (UiStart), draws before the first UiStart
// draw are not boundaries.
struct BoundaryState {
  bool armed = false;      // a scene (or post) draw was seen
  bool uiSeen = false;     // a UiStart draw was seen since arming
  bool small = false;      // a draw into a downscaled target (bloom / blur) since arming
  bool snapped = false;    // the snapshot of this frame was taken (one per frame: later UI draws with
                           // depth test, e.g. Source's VGUI after its depth clear, must not re-arm it)
  uint32_t j = 0;          // candidate draws counted since arming
  uint32_t posts = 0;      // post composites since the last scene draw
  void scene() { armed = true; uiSeen = false; small = false; j = 0; posts = 0; }
  // after a post composite, a depth-tested draw is UI drawn over the finished scene, not scene
  bool sceneEnded() const { return posts > 0; }
  void post() { armed = true; uiSeen = false; small = false; j = 0; ++posts; }
  // pack / unpack (carried across command buffers of one frame in an atomic)
  uint64_t pack() const;
  static BoundaryState unpack(uint64_t v);
};
// A candidate draw (into the UI image) with the pipeline's roles. Returns the boundary
// index this draw has (snapshot before it when it equals the target k), or -1 when the
// draw is not a boundary. uiRule: the active profile has a UiStart rule for this engine.
// postAfterSmall (structural post rule, Source): the first draw into the UI image after
// downscaled draws (bloom) is the post composite.
int boundaryIndex(BoundaryState& st, Role pipeRoles, bool uiRule, bool postAfterSmall = false);
// A non-candidate draw into a target of w x h while the UI image is uw x uh: marks
// downscaled post work (both sides <= 1/2).
void noteTarget(BoundaryState& st, uint32_t w, uint32_t h, uint32_t uw, uint32_t uh);

}  // namespace refrakt::layer::eng

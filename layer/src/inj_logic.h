// SPDX-License-Identifier: MIT-0
// Injector mode: pure decision logic (no Vulkan calls), unit tested in
// layer/tests/test_inj_logic.cpp. Lessons from parallax-cap folded in:
//  - draws are the whole frame's sum on an image, not the last pass's;
//  - MSAA scene depth is a candidate (it is resolved by compute), and a
//    single-sample image with < 10 % of the best plausible draws never wins;
//  - reversed-Z: vote on the far/sky clear value, fall back to the median z
//    (> 0.5 = standard) when no sample sits on 0 or 1; flat buffers don't vote.
#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace refrakt::layer::inj {

bool isDepthFormat(VkFormat f);
bool hasStencil(VkFormat f);
// A barrier whose layout is depth-only / stencil-only must name only that aspect.
VkImageAspectFlags barrierAspect(VkFormat f, VkImageLayout l);
VkImageAspectFlags fullAspect(VkFormat f);

// ---- main scene depth choice ------------------------------------------------
struct DepthCandidate {
  uint64_t id = 0;
  uint32_t width = 0, height = 0;
  VkFormat format = VK_FORMAT_UNDEFINED;
  uint32_t samples = 1, layers = 1;
  bool is2D = true;
  uint32_t draws = 0;  // whole frame, all passes on this image
};
struct PickParams {
  double minArea = 0.2, maxArea = 4.0;      // image area / swapchain area (dynamic res down to ~45 %/axis)
  double minAspect = 0.8, maxAspect = 1.25;  // (w/h) / (swapchain w/h); square shadow maps fail this
  double floorFrac = 0.1;                    // drop candidates below this fraction of the best draws
};
// Index into `c` of the main scene depth, or -1. Most draws among plausible
// sizes; ties go to the larger image.
int pickMainDepth(const std::vector<DepthCandidate>& c, uint32_t scW, uint32_t scH,
                  const PickParams& p = {});

// Copy at the end of a pass on the chosen image when it carries at least half
// of the biggest pass seen last frame on that image (the last such pass wins).
inline bool copyAtPassEnd(uint32_t passDraws, uint32_t prevMaxPassDraws) {
  return passDraws > 0 && uint64_t(passDraws) * 2 >= prevMaxPassDraws;
}

// ---- rendered area of the main depth ----------------------------------------
// A pass's renderArea is often the whole depth image while the 3D view is drawn into
// a smaller viewport: render scale / TSR / DLSS internal resolution in a padded buffer
// (UE5 at 75 %: view 1440x810 in a 1440x812 target), so stretching the renderArea
// to the output puts the depth up to ~3 px off the picture at the bottom. The
// viewport of the draws is what maps NDC to pixels: vote it per pass.
// Integer pixel rect of a viewport (negative height = Y-flipped viewport, same pixels).
VkRect2D viewportRect(const VkViewport& v);
struct ViewVote {
  VkRect2D r[3]{};
  uint32_t n[3]{};
  void add(const VkRect2D& rect, uint32_t draws);
  bool best(VkRect2D& out) const;  // the rect with the most draws (false: none)
};
// Area of the depth image to stretch to the output: the voted viewport when it is
// inside the image and covers >= 1/4 of the renderArea, else the renderArea, else the
// whole image.
VkRect2D resolveArea(const VkRect2D& renderArea, bool haveView, const VkRect2D& view, VkExtent2D image);

// ---- OpenGL on Zink: bottom-up framebuffer objects ------------------------------
// GL keeps row 0 of a framebuffer object at the BOTTOM; Zink stores it as Vulkan row 0,
// so a GL game that renders its 3D view into an FBO (Minecraft, most modern GL engines)
// has depth that is upside down relative to the presented image. The window-system
// framebuffer is drawn with a negative viewport height (Gallium Y_0_TOP) and is upright.
// mode: -1 auto (Zink only: flip when most draws of the main pass use a positive
// viewport height), 0 never, 1 always (REFRAKT_INJ_FLIP_Y).
bool depthFlipY(int mode, bool zink, uint32_t vpPosDraws, uint32_t vpNegDraws);
// "mesa zink" = VkApplicationInfo::pEngineName of Mesa's Zink driver.
bool isZinkEngine(const char* engineName);

// ---- reversed-Z ---------------------------------------------------------------
struct ZStats {
  bool flat = true;
  int farVote = -1;  // -1 no far region, 0 standard (far = 1), 1 reversed (far = 0)
  float median = 0.5f;  // of samples strictly inside (0, 1)
};
// One frame's probe samples of raw z in [0, 1].
ZStats analyseZ(const float* z, size_t n);
bool isFlat(const float* v, size_t n);

class ReversedZDetector {
 public:
  void add(const ZStats& s);
  bool reversed() const { return reversed_; }
  bool decided() const { return decided_; }
  size_t frames() const { return hist_.size(); }

 private:
  std::deque<ZStats> hist_;  // last 30 non-flat probes
  bool reversed_ = true, decided_ = false;
};

// Scale so that the p99 of disparity (reversed ? z : 1 - z) maps to ~1.
float disparityScale(const float* z, size_t n, bool reversed);

// ---- hybrid calibration (model = a * engine + b) --------------------------------
struct AffineFit {
  double a = 0, b = 0, r2 = 0;
  size_t n = 0;
  bool ok = false;
};
// Least squares over pairs with x > 0 (engine sky/far excluded) and finite y.
AffineFit fitAffine(const float* x, const float* y, size_t n);

// Applying the fit while engine depth is missing (menus, cut scenes, lost
// target): model output m is mapped into the engine's 0..1 inverse-depth scale,
// inv = clamp(k * m + c), k = scale / a, c = -scale * b / a (x = (m - b) / a is
// engine disparity, `scale` the resolve's disparity -> 0..1 factor).
struct CalibMap {
  float k = 1, c = 0;
  bool ok = false;
};
constexpr double kCalibMinR2 = 0.5;      // weaker fits are not applied
constexpr double kCalibMaxAgeSec = 120;  // nor fits older than this
CalibMap calibMap(const AffineFit& f, float scale, double ageSec);

// ---- depth source (EngineDepthProvider) ----------------------------------------
// Values match refrakt::DepthSource (provider.h).
enum class DepthPick : int { None = 0, Model = 1, Engine = 2, Calibrated = 3 };
// Presents without engine depth that keep the last engine image (re-pick of the
// main depth target, short gaps); must stay below kRetireAfter (injector.cpp).
constexpr uint64_t kDepthHoldPresents = 20;
// Presents without engine depth (since the start, or since it was last seen)
// before the raw AI model may stand in. The model mapped to the engine scale
// (hybrid fit) may stand in at once after the hold.
constexpr uint64_t kDepthRawFallbackPresents = 120;
// engine: engine depth this frame (or held); calibrated: model mapped to the
// engine scale is ready; model: the model has an output ([depth] enabled on);
// missingPresents: presents without engine depth.
DepthPick depthFallbackPick(bool engine, bool calibrated, bool model, uint64_t missingPresents);

// ---- motion vectors (velocity buffer) and G-buffer targets ------------------------
// Prior of a format being a velocity buffer; < 0 = never a candidate.
double mvFormatPrior(VkFormat f);
// Bytes per texel for the colour formats the recorder can dump raw (0 = unsupported).
uint32_t rawTexelBytes(VkFormat f);

// One frame's evidence on a colour image (whole frame, all command buffers).
struct MvUse {
  uint32_t attachWrites = 0;           // render passes drawing into it
  uint32_t attachWritesWithDepth = 0;  // ... whose depth attachment is the main depth
  uint32_t shaderWrites = 0;           // barriers after shader (compute/storage) writes
  uint32_t reads = 0;                  // write -> read layout/access transitions
  uint32_t readsWithDepth = 0;         // ... in the same barrier call as a main-depth read (or adjacent)
  void add(const MvUse& o) {
    attachWrites += o.attachWrites;
    attachWritesWithDepth += o.attachWritesWithDepth;
    shaderWrites += o.shaderWrites;
    reads += o.reads;
    readsWithDepth += o.readsWithDepth;
  }
};
struct MvCandidate {
  uint64_t id = 0;  // stable image id (creation serial)
  uint32_t width = 0, height = 0;
  VkFormat format = VK_FORMAT_UNDEFINED;
  uint32_t samples = 1;
  MvUse use;
};
struct MvScore {
  double score = 0;
  bool ok = false;
  std::string reasons;  // comma-separated evidence
};
// depthW/H: main depth extent (0 = unknown), scW/H: swapchain extent.
MvScore scoreMv(const MvCandidate& c, uint32_t depthW, uint32_t depthH, uint32_t scW, uint32_t scH);

// Smooths scores over frames (EMA) and keeps the top K with a little hysteresis.
class MvTracker {
 public:
  struct Pick {
    uint64_t id = 0;
    double score = 0;
    std::string reasons;
  };
  explicit MvTracker(size_t k = 3, double minScore = 4.0) : k_(k), min_(minScore) {}
  // One frame's candidates; returns the chosen ones, best first.
  const std::vector<Pick>& update(const std::vector<MvCandidate>& c, uint32_t depthW, uint32_t depthH, uint32_t scW,
                                  uint32_t scH);
  const std::vector<Pick>& picks() const { return picks_; }

 private:
  struct Ent {
    double ema = 0;
    std::string reasons;
    uint32_t missing = 0;
  };
  size_t k_;
  double min_;
  std::vector<std::pair<uint64_t, Ent>> ents_;
  std::vector<Pick> picks_;
};

// ---- pre-UI colour grab (HUD) ---------------------------------------------------------
// The scene is finished at the last "scene draw" (main depth attached, depth test
// on); the UI follows as draws with depth test off on the image that reaches the
// screen. The grab snapshots that image right before the k-th non-scene draw on it
// after the last scene draw of the frame (k = 0 normally; post-process quads drawn
// on the same image push it later). Each frame's snapshot S is compared with the
// final frame F on the GPU: the fraction of pixels that differ is the HUD share.
// A boundary is accepted after a few frames with a plausible share; too many
// differing pixels (S is pre-tonemap / another frame / a post pass follows) moves
// the search to the next k.

// Images worth snapshotting: same bits as the swapchain format (identical, or the
// UNORM/SRGB twin), same extent.
bool preUiCompatible(VkFormat image, VkFormat swapchain);
// The UI image is a 10-bit UNORM backbuffer (vkd3d-proton / D3D12 games: UE5 Palworld) while the
// swapchain is 8-bit: the snapshot needs a converting blit instead of a copy.
bool preUiNeedsBlit(VkFormat image, VkFormat swapchain);

// Draw classification on the recording side.
enum class PreDraw : uint8_t { Other, Scene, Candidate };
// inPass: inside a render pass; onMain: the pass's depth attachment is the main
// depth; depthTest: test enabled for this draw (-1 unknown = treat as on when a
// depth attachment is bound); candidate: the pass's first colour attachment is a
// snapshot-compatible image.
PreDraw classifyPreDraw(bool inPass, bool onMain, int depthTest, bool hasDepth, bool candidate);

class PreUiTracker {
 public:
  static constexpr double kGoodMax = 0.08;  // HUD share <= this: plausible (real HUDs 1-6 %; post-processing after the
                                            // boundary, e.g. Source bloom, shows up as ~30 %)
  // every share above kGoodMax votes bad (ambiguous ones too: a lock taken on a trivial
  // frame such as loading must not stick); kBadMin only documents the typical wrong-image level
  static constexpr double kBadMin = 0.3;
  static constexpr int kGoodToLock = 3;
  static constexpr int kBadToNext = 3;      // per boundary while searching
  static constexpr int kBadToUnlock = 60;   // locked: a long menu / cut scene unlocks
  static constexpr int kMissToUnlock = 120; // presents without any snapshot
  static constexpr int kMissToGiveUp = 60;  // searching at k > 0 without snapshots
  // A boundary must come within the first few draws after the scene: post passes are a
  // handful of fullscreen draws, a UI is many. Locking at a late k means S already holds
  // UI (TF2 MOTD: k 7 looked clean because the menu was inside S), so give up instead.
  static constexpr int kMaxK = 4;
  static constexpr int kCooldown = 600;     // presents before the search restarts
  // GPU result for a present that had a snapshot taken at boundary `k`.
  void feed(int k, double diffFrac);
  // Engine profile with a structural boundary (Source): the boundary is known, the share check only
  // has to reject menus / loading screens, and real HUDs with soft panel shadows reach 15 % (TF2).
  static constexpr double kGoodMaxProfile = 0.25;
  void setGoodMax(double g) { goodMax_ = g; }
  // Engine profile: the boundary is known up to a few draws (UE: k 1 = after the Slate viewport
  // composite), so the search must not wander further after a transient menu / popup.
  void setMaxK(int k) { maxK_ = k < 0 ? 0 : (k > kMaxK ? kMaxK : k); }
  // and starts there (UE: k 0 is before the viewport composite, S would hold no scene)
  void setMinK(int k) {
    minK_ = k < 0 ? 0 : (k > kMaxK ? kMaxK : k);
    if (k_ < minK_) k_ = minK_;
  }
  double goodMax() const { return goodMax_; }
  // A present without a snapshot (no scene draw / boundary not reached).
  void miss();
  int target() const { return cooldown_ > 0 ? -1 : k_; }  // -1: do not snapshot
  bool locked() const { return locked_; }
  // Composite with the snapshot this present (locked and no recent bad frame).
  bool use() const { return locked_ && bad_ == 0; }
  int good() const { return good_; }
  int bad() const { return bad_; }
  int searches() const { return searches_; }

 private:
  int k_ = 0, good_ = 0, bad_ = 0, miss_ = 0, cooldown_ = 0, searches_ = 0;
  double goodMax_ = kGoodMax;
  int maxK_ = kMaxK, minK_ = 0;
  bool locked_ = false;
};

// Per-pixel alpha of the HUD over the scene from one frame, F = a*H + (1-a)*S with
// H unknown in [0, 1]: the smallest a that explains F (lower bound, exact for opaque
// white/black). Per channel max; differences below `eps` (dither) count as 0.
float preUiAlphaMin(const float f[3], const float s[3], float eps = 1.5f / 255.0f);

// ---- clip recording ------------------------------------------------------------------
// REFRAKT_RECORD_TRIGGER file content -> recording on? (exists and first byte != '0';
// an empty file counts as on). n = bytes read, < 0 = file missing.
inline bool triggerOn(const char* buf, long n) { return n == 0 || (n > 0 && buf[0] != '0'); }

// Staging-ring admission: a burst of `burst` consecutive frames starts only when
// that many ring slots are free, so consecutive pairs survive a lagging writer.
struct ClipGate {
  uint32_t burst = 1;
  uint32_t left = 0;  // frames still reserved in the current burst
  uint64_t dropped = 0;
  // want: this frame should be recorded; freeSlots: staging slots free now.
  bool decide(bool want, uint32_t freeSlots);
  void broken() { left = 0; }  // a frame of the burst could not be recorded
};

// ---- recorder -------------------------------------------------------------------
struct RecTarget {
  std::string kind;  // "mv" or "gbuf"
  int index = 0;     // mv rank / G-buffer attachment index
  std::string file;
  uint32_t w = 0, h = 0;
  int format = 0;
  double score = 0;
  std::string reasons;
  uint64_t id = 0;  // stable image id
  uint32_t copies = 0;
};

struct RecordMeta {
  int clip = 0;
  uint64_t dropped = 0;
  uint64_t depthCopies = 0;
  std::vector<RecTarget> targets;
  int frame = 0;
  double t = 0;
  uint64_t present = 0;
  int colorspace = 0;
  uint32_t cw = 0, ch = 0;
  int colorFormat = 0;
  uint32_t dw = 0, dh = 0;
  int depthFormat = VK_FORMAT_D32_SFLOAT;  // what the file holds (resolved raw z, f32)
  int srcDepthFormat = 0;
  uint32_t samples = 1;
  uint32_t renderW = 0, renderH = 0;
  uint32_t draws = 0;
  int reversedGuess = -1;
  int preUiK = -1;  // >= 0: a HUD-free pre-UI colour part ("preui", swapchain format) at that boundary
  bool hasViewProj = false;  // engine camera of this frame's depth (REFRAKT_CAMERA)
  float viewProj[16] = {};   // clip-from-world, row-major
};
// One frames.jsonl line (with '\n'), in the layout ml/refrakt_ml/ingest.py reads.
std::string recordJson(const RecordMeta& m);
std::string recordFileName(int frame, const char* tag);  // "f000012.depth.raw"
// Bytes per texel of a colour format as written by vkCmdCopyImageToBuffer, 0 = unsupported.
uint32_t colorBytes(VkFormat f);

}  // namespace refrakt::layer::inj

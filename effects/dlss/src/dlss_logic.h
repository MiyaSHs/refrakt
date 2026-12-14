// SPDX-License-Identifier: MIT-0
// Pure logic for the dlss_dlaa effect (no Vulkan, no NVIDIA headers): library
// search order, motion-vector scale, NGX result names. Unit tested.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace refrakt::dlss {

// Candidate paths for the NGX core library, in the order they are tried.
// Bring-your-own first: <byoDir>/libnvidia-ngx.so.1 (when byoDir is non-empty),
// then the plain soname so the dynamic loader picks the driver's copy.
std::vector<std::string> coreLibraryCandidates(const std::string& byoDir);

// Bring-your-own directory: $REFRAKT_NGX_DIR, else $XDG_DATA_HOME/refrakt/ngx,
// else $HOME/.local/share/refrakt/ngx. Returned even if it does not exist.
std::string byoDirFromEnv(const char* refraktNgxDir, const char* xdgDataHome, const char* home);

// Extra feature search paths handed to NGX (FeatureCommonInfo.PathListInfo):
// the BYO dir first (if it exists on disk, checked by the caller), then the
// driver's library dir. Duplicates and empty entries removed.
std::vector<std::string> featureSearchPaths(const std::string& byoDir, bool byoExists,
                                            const std::string& driverLibDir);

// User model directory for NGX (snippets / OTA model cache): $REFRAKT_NGX_MODEL_DIR,
// else <byoDir>/models when that exists (checked by the caller), else empty
// (NGX default). NGX takes it from a JSON config file named by $__NGX_CONF_FILE
// (key "ngx_models_path", found in the driver core); see ngxConfJson().
std::string modelDirFrom(const char* refraktModelDir, const std::string& byoDir, bool byoModelsExists);
// Contents of that config file. Backslashes/quotes in the path are escaped.
std::string ngxConfJson(const std::string& modelDir);

// NGX shutdown policy. The driver core's NVSDK_NGX_VULKAN_Shutdown1(VkDevice)
// crashes (with a live device and with nullptr); the deprecated no-argument
// NVSDK_NGX_VULKAN_Shutdown() works, and re-init on a new device then works
// too (refrakt-ngx-probe --cycles 2 --shutdown old). Without a shutdown,
// init on a second device segfaults. So: shut down when the last NGX device
// goes away. REFRAKT_NGX_SHUTDOWN=0 keeps NGX alive (no re-init possible).
enum class ShutdownAction { None, Shutdown };
ShutdownAction shutdownAction(int ngxDevicesLeft, bool haveShutdown0, const char* envShutdown);

// refrakt's motion provider stores "px offset to the previous frame" (where the
// pixel was last frame, relative to now). NGX expects MVs in pixels too when
// MV_Scale is 1 and the convention is the same (current -> previous), so the
// scale is +1 per axis; `invert` flips the sign for providers with the
// opposite convention. Render res == output res (DLAA), so no res scaling.
struct MvScale { float x, y; };
MvScale mvScale(bool invert);

// Ray Reconstruction camera matrices. refrakt has no camera, so they describe
// the pseudo view space its depth effects use (effects/screenspace
// ss_view.glsl): left-handed, x right, y up, z forward, near = 1, far =
// depthRatio, vertical FOV assumed (`fov` param). The depth handed to NGX is
// refrakt's relative inverse depth with DepthInverted, which is exactly the
// reversed-Z depth of that projection: d = n (f - z) / (z (f - n)).
// Layout: D3D / DLSS SDK convention, row-vector (clip = v * M), stored row-major
// as 16 floats. WorldToView is identity (the normals guide is in view space).
void identityMatrix(float out[16]);
// Reversed-Z perspective: row 0 = (1/(tanY*aspect),0,0,0), row 1 = (0,1/tanY,0,0),
// row 2 = (0,0,-n/(f-n),1), row 3 = (0,0,n f/(f-n),0).
void viewToClipMatrix(float vfovDeg, float aspect, float nearZ, float farZ, float out[16]);

// Human-readable NGX result (NVSDK_NGX_Result values from the public SDK docs).
const char* resultName(uint32_t r);
inline bool succeeded(uint32_t r) { return (r & 0xFFF00000u) != 0xBAD00000u; }

}  // namespace refrakt::dlss

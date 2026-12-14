// SPDX-License-Identifier: MIT-0
#include "dlss_logic.h"

#include <algorithm>
#include <cmath>

namespace refrakt::dlss {

std::vector<std::string> coreLibraryCandidates(const std::string& byoDir) {
  std::vector<std::string> out;
  if (!byoDir.empty()) out.push_back(byoDir + "/libnvidia-ngx.so.1");
  out.push_back("libnvidia-ngx.so.1");
  return out;
}

std::string byoDirFromEnv(const char* refraktNgxDir, const char* xdgDataHome, const char* home) {
  if (refraktNgxDir && *refraktNgxDir) return refraktNgxDir;
  if (xdgDataHome && *xdgDataHome) return std::string(xdgDataHome) + "/refrakt/ngx";
  if (home && *home) return std::string(home) + "/.local/share/refrakt/ngx";
  return {};
}

std::vector<std::string> featureSearchPaths(const std::string& byoDir, bool byoExists,
                                            const std::string& driverLibDir) {
  std::vector<std::string> out;
  auto add = [&](const std::string& p) {
    if (p.empty()) return;
    if (std::find(out.begin(), out.end(), p) == out.end()) out.push_back(p);
  };
  if (byoExists) add(byoDir);
  add(driverLibDir);
  return out;
}

std::string modelDirFrom(const char* refraktModelDir, const std::string& byoDir, bool byoModelsExists) {
  if (refraktModelDir && *refraktModelDir) return refraktModelDir;
  if (byoModelsExists && !byoDir.empty()) return byoDir + "/models";
  return {};
}

std::string ngxConfJson(const std::string& modelDir) {
  std::string esc;
  for (char ch : modelDir) {
    if (ch == '\\' || ch == '"') esc += '\\';
    esc += ch;
  }
  return "{\n  \"file_format_version\": \"1.0.0\",\n  \"ngx_models_path\": \"" + esc + "\"\n}\n";
}

ShutdownAction shutdownAction(int ngxDevicesLeft, bool haveShutdown0, const char* envShutdown) {
  if (ngxDevicesLeft > 0 || !haveShutdown0) return ShutdownAction::None;
  if (envShutdown && (envShutdown[0] == '0' || envShutdown[0] == 'n' || envShutdown[0] == 'N'))
    return ShutdownAction::None;
  return ShutdownAction::Shutdown;
}

MvScale mvScale(bool invert) {
  const float s = invert ? -1.f : 1.f;
  return {s, s};
}

void identityMatrix(float out[16]) {
  for (int i = 0; i < 16; ++i) out[i] = (i % 5 == 0) ? 1.f : 0.f;
}

void viewToClipMatrix(float vfovDeg, float aspect, float nearZ, float farZ, float out[16]) {
  const float fov = std::clamp(vfovDeg, 20.f, 140.f) * 3.14159265358979f / 180.f;
  const float ty = std::tan(fov * 0.5f);
  const float a = aspect > 0.f ? aspect : 1.f;
  const float n = nearZ > 0.f ? nearZ : 1.f;
  const float f = farZ > n * 1.001f ? farZ : n * 1.001f;
  for (int i = 0; i < 16; ++i) out[i] = 0.f;
  out[0] = 1.f / (ty * a);
  out[5] = 1.f / ty;
  out[10] = -n / (f - n);
  out[11] = 1.f;
  out[14] = n * f / (f - n);
}

const char* resultName(uint32_t r) {
  switch (r) {
    case 0x1: return "Success";
    case 0xBAD00000u: return "Fail";
    case 0xBAD00001u: return "FeatureNotSupported";
    case 0xBAD00002u: return "PlatformError";
    case 0xBAD00003u: return "FeatureAlreadyExists";
    case 0xBAD00004u: return "FeatureNotFound";
    case 0xBAD00005u: return "InvalidParameter";
    case 0xBAD00006u: return "ScratchBufferTooSmall";
    case 0xBAD00007u: return "NotInitialized";
    case 0xBAD00008u: return "UnsupportedInputFormat";
    case 0xBAD00009u: return "RWFlagMissing";
    case 0xBAD0000Au: return "MissingInput";
    case 0xBAD0000Bu: return "UnableToInitializeFeature";
    case 0xBAD0000Cu: return "OutOfDate";
    case 0xBAD0000Du: return "OutOfGPUMemory";
    case 0xBAD0000Eu: return "UnsupportedFormat";
    case 0xBAD0000Fu: return "UnableToWriteToAppDataPath";
    case 0xBAD00010u: return "UnsupportedParameter";
    case 0xBAD00011u: return "Denied";
    case 0xBAD00012u: return "NotImplemented";
    default: return "Unknown";
  }
}

}  // namespace refrakt::dlss

// Copyright (C) 2016-2021, Intel Corporation
// SPDX-License-Identifier: MIT
//
// GLSL port of XeGTAO (https://github.com/GameTechDev/XeGTAO, Source/Rendering/
// Shaders/XeGTAO.hlsli + XeGTAO.h + vaGTAO.hlsl, master @ 2021 "v1.30") for
// refrakt's refrakt_gtao / refrakt_ssgi. See README.refrakt for what changed.
// XeGTAO is based on GTAO/GTSO "Jimenez et al. / Practical Real-Time
// Strategies for Accurate Indirect Occlusion". Original implementation:
// Filip Strugar, Steve Mccalla (Intel).
//
// The includer must define, before including this file:
//   float xe_sample_z(vec2 uv, float mip);   // viewspace z at uv, depth MIP `mip`
//   vec2  xe_load_ao_edges(ivec2 px);        // (visibility, packed edges), clamped coords
#ifndef XEGTAO_GLSL
#define XEGTAO_GLSL

#define XE_GTAO_PI 3.1415926535897932384626433832795
#define XE_GTAO_PI_HALF 1.5707963267948966192313216916398
#define XE_GTAO_DEPTH_MIP_LEVELS 5

// XeGTAO.h defaults (auto-tuned against ray-traced ground truth by Intel).
#define XE_GTAO_DEFAULT_RADIUS_MULTIPLIER 1.457
#define XE_GTAO_DEFAULT_FALLOFF_RANGE 0.615
#define XE_GTAO_DEFAULT_SAMPLE_DISTRIBUTION_POWER 2.0
#define XE_GTAO_DEFAULT_THIN_OCCLUDER_COMPENSATION 0.0
#define XE_GTAO_DEFAULT_FINAL_VALUE_POWER 2.2
#define XE_GTAO_DEFAULT_DEPTH_MIP_SAMPLING_OFFSET 3.30

struct XeGtaoConsts {
    vec2 viewportPixelSize;        // 1 / viewport size
    vec2 ndcToViewMul;             // (2 tanHalfFovX, -2 tanHalfFovY)
    vec2 ndcToViewAdd;             // (-tanHalfFovX, tanHalfFovY)
    vec2 ndcToViewMulXPixelSize;   // ndcToViewMul * viewportPixelSize
    float effectRadius;            // viewspace radius
    float effectFalloffRange;
    float radiusMultiplier;
    float finalValuePower;
    float sampleDistributionPower;
    float thinOccluderCompensation;
    float depthMipSamplingOffset;
    // refrakt: silhouette guard strength (0 = off = upstream XeGTAO). A sample
    // nearer than the centre by more than the effect radius AND by more than
    // silhouetteRelGap x centre z, seen within ~18 deg of the view ray (cos >
    // 0.95: a jump towards the camera, not a floor or wall rising in a crease),
    // is a silhouette on the centre's FAR side; the
    // slice side then drops the occlusion it gathered (mix towards the low
    // horizon by this strength) and ignores the rest of the side.
    float silhouetteGuard;
    float silhouetteRelGap;
};

float xe_sample_z(vec2 uv, float mip);
vec2 xe_load_ao_edges(ivec2 px);

vec3 XeGTAO_ComputeViewspacePosition(vec2 screenPos, float viewspaceDepth, XeGtaoConsts c)
{
    return vec3((c.ndcToViewMul * screenPos + c.ndcToViewAdd) * viewspaceDepth, viewspaceDepth);
}

vec4 XeGTAO_CalculateEdges(float centerZ, float leftZ, float rightZ, float topZ, float bottomZ)
{
    vec4 edgesLRTB = vec4(leftZ, rightZ, topZ, bottomZ) - centerZ;
    float slopeLR = (edgesLRTB.y - edgesLRTB.x) * 0.5;
    float slopeTB = (edgesLRTB.w - edgesLRTB.z) * 0.5;
    vec4 edgesLRTBSlopeAdjusted = edgesLRTB + vec4(slopeLR, -slopeLR, slopeTB, -slopeTB);
    edgesLRTB = min(abs(edgesLRTB), abs(edgesLRTBSlopeAdjusted));
    return clamp(1.25 - edgesLRTB / (centerZ * 0.011), 0.0, 1.0);
}

// 2 bits per edge (0, 1/3, 2/3, 1).
float XeGTAO_PackEdges(vec4 edgesLRTB)
{
    edgesLRTB = round(clamp(edgesLRTB, 0.0, 1.0) * 2.9);
    return dot(edgesLRTB, vec4(64.0 / 255.0, 16.0 / 255.0, 4.0 / 255.0, 1.0 / 255.0));
}

vec4 XeGTAO_UnpackEdges(float packedValF)
{
    uint packedVal = uint(packedValF * 255.5);
    vec4 e;
    e.x = float((packedVal >> 6) & 3u) / 3.0;
    e.y = float((packedVal >> 4) & 3u) / 3.0;
    e.z = float((packedVal >> 2) & 3u) / 3.0;
    e.w = float((packedVal >> 0) & 3u) / 3.0;
    return clamp(e, 0.0, 1.0);
}

// Edge-aware viewspace normal: the four quadrant cross products, a quadrant
// only counts when both of its sides are on the same surface (best-of-4).
// refrakt change: flipped to face the camera (our depth can be noisy).
vec3 XeGTAO_CalculateNormal(vec4 edgesLRTB, vec3 pixCenterPos, vec3 pixLPos, vec3 pixRPos, vec3 pixTPos,
                            vec3 pixBPos)
{
    vec4 acceptedNormals = clamp(vec4(edgesLRTB.x * edgesLRTB.z, edgesLRTB.z * edgesLRTB.y,
                                      edgesLRTB.y * edgesLRTB.w, edgesLRTB.w * edgesLRTB.x) + 0.01,
                                 0.0, 1.0);
    pixLPos = normalize(pixLPos - pixCenterPos);
    pixRPos = normalize(pixRPos - pixCenterPos);
    pixTPos = normalize(pixTPos - pixCenterPos);
    pixBPos = normalize(pixBPos - pixCenterPos);
    vec3 pixelNormal = acceptedNormals.x * cross(pixLPos, pixTPos) + acceptedNormals.y * cross(pixTPos, pixRPos) +
                       acceptedNormals.z * cross(pixRPos, pixBPos) + acceptedNormals.w * cross(pixBPos, pixLPos);
    pixelNormal = normalize(pixelNormal);
    if (dot(pixelNormal, -pixCenterPos) < 0.0) pixelNormal = -pixelNormal;
    return pixelNormal;
}

// input [-1, 1], output [0, PI] (Lagarde's GCN-friendly acos).
float XeGTAO_FastACos(float inX)
{
    float x = abs(inX);
    float res = -0.156583 * x + XE_GTAO_PI_HALF;
    res *= sqrt(max(1.0 - x, 0.0));
    return (inX >= 0.0) ? res : XE_GTAO_PI - res;
}

// Hilbert curve (level 6, 64x64) driving the R2 sequence: XeGTAO's
// SpatioTemporalNoise (vaGTAO.hlsl). temporalIndex = frame % 64 with temporal
// accumulation, 0 otherwise.
uint XeGTAO_HilbertIndex(uint posX, uint posY)
{
    uint index = 0u;
    for (uint curLevel = 32u; curLevel > 0u; curLevel /= 2u) {
        uint regionX = (posX & curLevel) > 0u ? 1u : 0u;
        uint regionY = (posY & curLevel) > 0u ? 1u : 0u;
        index += curLevel * curLevel * ((3u * regionX) ^ regionY);
        if (regionY == 0u) {
            if (regionX == 1u) {
                posX = 63u - posX;
                posY = 63u - posY;
            }
            uint temp = posX;
            posX = posY;
            posY = temp;
        }
    }
    return index;
}
vec2 XeGTAO_SpatioTemporalNoise(uvec2 pixCoord, uint temporalIndex)
{
    uint index = XeGTAO_HilbertIndex(pixCoord.x & 63u, pixCoord.y & 63u);
    index += 288u * (temporalIndex % 64u);
    return fract(0.5 + float(index) * vec2(0.75487766624669276005, 0.5698402909980532659114));
}

// Main pass ("Algorithm 1" of the GTAO paper as implemented by XeGTAO).
// pixCoord/normalizedScreenPos are in the AO buffer's resolution; viewspaceZ is
// the center depth (already pushed towards the camera by the caller) and
// viewspaceNormal the in-place generated normal. Returns visibility (not yet
// clamped/scaled; XeGTAO stores visibility / 1.5 in UNORM, we keep floats).
float XeGTAO_MainPass(vec2 normalizedScreenPos, float sliceCount, float stepsPerSlice, vec2 localNoise,
                      vec3 viewspaceNormal, float viewspaceZ, XeGtaoConsts consts)
{
    const vec3 pixCenterPos = XeGTAO_ComputeViewspacePosition(normalizedScreenPos, viewspaceZ, consts);
    const vec3 viewVec = normalize(-pixCenterPos);

    const float effectRadius = consts.effectRadius * consts.radiusMultiplier;
    const float sampleDistributionPower = consts.sampleDistributionPower;
    const float thinOccluderCompensation = consts.thinOccluderCompensation;
    const float falloffRange = consts.effectFalloffRange * effectRadius;
    const float falloffFrom = effectRadius * (1.0 - consts.effectFalloffRange);
    const float falloffMul = -1.0 / falloffRange;
    const float falloffAdd = falloffFrom / falloffRange + 1.0;

    float visibility = 0.0;
    const float noiseSlice = localNoise.x;
    const float noiseSample = localNoise.y;
    const float pixelTooCloseThreshold = 1.3;
    const vec2 pixelDirRBViewspaceSizeAtCenterZ = viewspaceZ * consts.ndcToViewMulXPixelSize;
    float screenspaceRadius = effectRadius / pixelDirRBViewspaceSizeAtCenterZ.x;
    // fade out for small screen radii
    visibility += clamp((10.0 - screenspaceRadius) / 100.0, 0.0, 1.0) * 0.5;
    const float minS = pixelTooCloseThreshold / screenspaceRadius;

    for (float slice = 0.0; slice < sliceCount; slice++) {
        float sliceK = (slice + noiseSlice) / sliceCount;
        float phi = sliceK * XE_GTAO_PI;
        float cosPhi = cos(phi);
        float sinPhi = sin(phi);
        vec2 omega = vec2(cosPhi, -sinPhi);
        omega *= screenspaceRadius;
        const vec3 directionVec = vec3(cosPhi, sinPhi, 0.0);
        const vec3 orthoDirectionVec = directionVec - (dot(directionVec, viewVec) * viewVec);
        const vec3 axisVec = normalize(cross(orthoDirectionVec, viewVec));
        vec3 projectedNormalVec = viewspaceNormal - axisVec * dot(viewspaceNormal, axisVec);
        float signNorm = sign(dot(orthoDirectionVec, projectedNormalVec));
        float projectedNormalVecLength = length(projectedNormalVec);
        float cosNorm = clamp(dot(projectedNormalVec, viewVec) / projectedNormalVecLength, 0.0, 1.0);
        float n = signNorm * XeGTAO_FastACos(cosNorm);
        const float lowHorizonCos0 = cos(n + XE_GTAO_PI_HALF);
        const float lowHorizonCos1 = cos(n - XE_GTAO_PI_HALF);
        float horizonCos0 = lowHorizonCos0;
        float horizonCos1 = lowHorizonCos1;
        // refrakt: far-side silhouette guard state per side
        bool done0 = false, done1 = false;
        const float silGap = max(effectRadius, consts.silhouetteRelGap * viewspaceZ);
        const bool guard = consts.silhouetteGuard > 0.0;

        for (float stp = 0.0; stp < stepsPerSlice; stp++) {
            // R1 sequence
            const float stepBaseNoise = float(slice + stp * stepsPerSlice) * 0.6180339887498948482;
            float stepNoise = fract(noiseSample + stepBaseNoise);
            float s = (stp + stepNoise) / stepsPerSlice;
            s = pow(s, sampleDistributionPower);
            s += minS;
            vec2 sampleOffset = s * omega;
            float sampleOffsetLength = length(sampleOffset);
            const float mipLevel = clamp(log2(sampleOffsetLength) - consts.depthMipSamplingOffset, 0.0,
                                         float(XE_GTAO_DEPTH_MIP_LEVELS - 1));
            // snap to pixel center
            sampleOffset = round(sampleOffset) * consts.viewportPixelSize;

            vec2 sampleScreenPos0 = normalizedScreenPos + sampleOffset;
            float SZ0 = xe_sample_z(sampleScreenPos0, mipLevel);
            vec3 samplePos0 = XeGTAO_ComputeViewspacePosition(sampleScreenPos0, SZ0, consts);
            vec2 sampleScreenPos1 = normalizedScreenPos - sampleOffset;
            float SZ1 = xe_sample_z(sampleScreenPos1, mipLevel);
            vec3 samplePos1 = XeGTAO_ComputeViewspacePosition(sampleScreenPos1, SZ1, consts);

            vec3 sampleDelta0 = samplePos0 - pixCenterPos;
            vec3 sampleDelta1 = samplePos1 - pixCenterPos;
            float sampleDist0 = length(sampleDelta0);
            float sampleDist1 = length(sampleDelta1);
            vec3 sampleHorizonVec0 = sampleDelta0 / sampleDist0;
            vec3 sampleHorizonVec1 = sampleDelta1 / sampleDist1;

            // thickness heuristic: discard samples behind the center sooner
            float falloffBase0 = length(vec3(sampleDelta0.xy, sampleDelta0.z * (1.0 + thinOccluderCompensation)));
            float falloffBase1 = length(vec3(sampleDelta1.xy, sampleDelta1.z * (1.0 + thinOccluderCompensation)));
            float weight0 = clamp(falloffBase0 * falloffMul + falloffAdd, 0.0, 1.0);
            float weight1 = clamp(falloffBase1 * falloffMul + falloffAdd, 0.0, 1.0);

            float shc0 = dot(sampleHorizonVec0, viewVec);
            float shc1 = dot(sampleHorizonVec1, viewVec);
            shc0 = mix(lowHorizonCos0, shc0, weight0);
            shc1 = mix(lowHorizonCos1, shc1, weight1);
            if (guard) {
                // refrakt: estimated depth bends the background towards the
                // silhouette (a ramp or a "moat" a few texels wide on the far
                // side); those samples would occlude the background next to
                // every foreground object (AO halo). Drop the side's occlusion
                // once its march meets a silhouette.
                if (!done0 && (viewspaceZ - SZ0) > silGap && dot(sampleHorizonVec0, viewVec) > 0.95) {
                    horizonCos0 = mix(horizonCos0, lowHorizonCos0, consts.silhouetteGuard);
                    done0 = true;
                }
                if (!done1 && (viewspaceZ - SZ1) > silGap && dot(sampleHorizonVec1, viewVec) > 0.95) {
                    horizonCos1 = mix(horizonCos1, lowHorizonCos1, consts.silhouetteGuard);
                    done1 = true;
                }
                if (done0) shc0 = lowHorizonCos0;
                if (done1) shc1 = lowHorizonCos1;
            }
            horizonCos0 = max(horizonCos0, shc0);
            horizonCos1 = max(horizonCos1, shc1);
        }

        // fudge for slight overdarkening on high slopes
        projectedNormalVecLength = mix(projectedNormalVecLength, 1.0, 0.05);

        float h0 = -XeGTAO_FastACos(horizonCos1);
        float h1 = XeGTAO_FastACos(horizonCos0);
        float iarc0 = (cosNorm + 2.0 * h0 * sin(n) - cos(2.0 * h0 - n)) / 4.0;
        float iarc1 = (cosNorm + 2.0 * h1 * sin(n) - cos(2.0 * h1 - n)) / 4.0;
        float localVisibility = projectedNormalVecLength * (iarc0 + iarc1);
        visibility += localVisibility;
    }
    visibility /= sliceCount;
    visibility = pow(max(visibility, 0.0), consts.finalValuePower);
    visibility = max(0.03, visibility);
    return visibility;
}

// Weighted average depth MIP filter (XeGTAO_DepthMIPFilter).
float XeGTAO_DepthMIPFilter(float depth0, float depth1, float depth2, float depth3, XeGtaoConsts consts)
{
    float maxDepth = max(max(depth0, depth1), max(depth2, depth3));
    const float depthRangeScaleFactor = 0.75;
    const float effectRadius = depthRangeScaleFactor * consts.effectRadius * consts.radiusMultiplier;
    const float falloffRange = consts.effectFalloffRange * effectRadius;
    const float falloffFrom = effectRadius * (1.0 - consts.effectFalloffRange);
    const float falloffMul = -1.0 / falloffRange;
    const float falloffAdd = falloffFrom / falloffRange + 1.0;
    float weight0 = clamp((maxDepth - depth0) * falloffMul + falloffAdd, 0.0, 1.0);
    float weight1 = clamp((maxDepth - depth1) * falloffMul + falloffAdd, 0.0, 1.0);
    float weight2 = clamp((maxDepth - depth2) * falloffMul + falloffAdd, 0.0, 1.0);
    float weight3 = clamp((maxDepth - depth3) * falloffMul + falloffAdd, 0.0, 1.0);
    float weightSum = weight0 + weight1 + weight2 + weight3;
    return (weight0 * depth0 + weight1 * depth1 + weight2 * depth2 + weight3 * depth3) / max(weightSum, 1e-6);
}

// Edge-aware 3x3 spatial denoise (XeGTAO_Denoise), one pixel per invocation
// instead of XeGTAO's 2 with gathers. blurAmount = DenoiseBlurBeta (1.2) on the
// last pass, / 5 on earlier ones.
float XeGTAO_Denoise(ivec2 pixCoord, float blurAmount)
{
    const float diagWeight = 0.85 * 0.5;
    vec2 c = xe_load_ao_edges(pixCoord);
    vec2 L = xe_load_ao_edges(pixCoord + ivec2(-1, 0));
    vec2 R = xe_load_ao_edges(pixCoord + ivec2(1, 0));
    vec2 T = xe_load_ao_edges(pixCoord + ivec2(0, -1));
    vec2 B = xe_load_ao_edges(pixCoord + ivec2(0, 1));
    float vTL = xe_load_ao_edges(pixCoord + ivec2(-1, -1)).x;
    float vTR = xe_load_ao_edges(pixCoord + ivec2(1, -1)).x;
    float vBL = xe_load_ao_edges(pixCoord + ivec2(-1, 1)).x;
    float vBR = xe_load_ao_edges(pixCoord + ivec2(1, 1)).x;

    vec4 edgesL = XeGTAO_UnpackEdges(L.y);
    vec4 edgesT = XeGTAO_UnpackEdges(T.y);
    vec4 edgesR = XeGTAO_UnpackEdges(R.y);
    vec4 edgesB = XeGTAO_UnpackEdges(B.y);
    vec4 edgesC = XeGTAO_UnpackEdges(c.y);
    // enforce symmetry
    edgesC *= vec4(edgesL.y, edgesR.x, edgesT.w, edgesB.z);
    // small leak with 3-4 edges: less spatial/temporal aliasing
    const float leak_threshold = 2.5;
    const float leak_strength = 0.5;
    float edginess = (clamp(4.0 - leak_threshold - dot(edgesC, vec4(1.0)), 0.0, 1.0) / (4.0 - leak_threshold)) *
                     leak_strength;
    edgesC = clamp(edgesC + edginess, 0.0, 1.0);

    float weightTL = diagWeight * (edgesC.x * edgesL.z + edgesC.z * edgesT.x);
    float weightTR = diagWeight * (edgesC.z * edgesT.y + edgesC.y * edgesR.z);
    float weightBL = diagWeight * (edgesC.w * edgesB.x + edgesC.x * edgesL.w);
    float weightBR = diagWeight * (edgesC.y * edgesR.w + edgesC.w * edgesB.y);

    float sumWeight = blurAmount;
    float sum = c.x * sumWeight;
    sum += L.x * edgesC.x; sumWeight += edgesC.x;
    sum += R.x * edgesC.y; sumWeight += edgesC.y;
    sum += T.x * edgesC.z; sumWeight += edgesC.z;
    sum += B.x * edgesC.w; sumWeight += edgesC.w;
    sum += vTL * weightTL; sumWeight += weightTL;
    sum += vTR * weightTR; sumWeight += weightTR;
    sum += vBL * weightBL; sumWeight += weightBL;
    sum += vBR * weightBR; sumWeight += weightBR;
    return sum / sumWeight;
}

#endif

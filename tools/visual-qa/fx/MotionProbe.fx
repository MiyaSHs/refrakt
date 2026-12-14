// SPDX-License-Identifier: MIT-0
// Visual-QA probe for refrakt's shared .fx motion textures (tools/visual-qa/motion_e2e.sh).
// Reads the three bound names and writes the UV delta into the colour so the
// dumped processed.png can be decoded: r = 0.5 + K * mv.x, g = 0.5 + K * mv.y
// (K = MOTION_PROBE_SCALE). Left third: texMotionVectors; middle third:
// Deferred::MotionVectorsTex; right third: MotVectTexVort. The bottom 8 % of
// the screen is a calibration strip (0.25 / 0.5 / 0.75 grey) to check that the
// dump maps the written values linearly.
#include "ReShade.fxh"

#ifndef MOTION_PROBE_SCALE
	#define MOTION_PROBE_SCALE 100.0
#endif

texture texMotionVectors { Width = BUFFER_WIDTH; Height = BUFFER_HEIGHT; Format = RG16F; };
sampler sProbeMV { Texture = texMotionVectors; MagFilter = POINT; MinFilter = POINT; MipFilter = POINT; };
namespace Deferred {
	texture MotionVectorsTex { Width = BUFFER_WIDTH; Height = BUFFER_HEIGHT; Format = RG16F; };
	sampler sMotionVectorsTex { Texture = MotionVectorsTex; MagFilter = POINT; MinFilter = POINT; MipFilter = POINT; };
}
texture MotVectTexVort { Width = BUFFER_WIDTH; Height = BUFFER_HEIGHT; Format = RG16F; };
sampler sProbeVort { Texture = MotVectTexVort; MagFilter = POINT; MinFilter = POINT; MipFilter = POINT; };

float4 MotionProbePS(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
	if (uv.y > 0.92)
	{
		float v = uv.x < 1.0 / 3.0 ? 0.25 : (uv.x < 2.0 / 3.0 ? 0.5 : 0.75);
		return float4(v, v, v, 1.0);
	}
	float2 mv = uv.x < 1.0 / 3.0 ? tex2D(sProbeMV, uv).xy
	          : (uv.x < 2.0 / 3.0 ? tex2D(Deferred::sMotionVectorsTex, uv).xy : tex2D(sProbeVort, uv).xy);
	return float4(saturate(0.5 + MOTION_PROBE_SCALE * mv), 0.0, 1.0);
}

technique MotionProbe
{
	pass { VertexShader = PostProcessVS; PixelShader = MotionProbePS; }
}

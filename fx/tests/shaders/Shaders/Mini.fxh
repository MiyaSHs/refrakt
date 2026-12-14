// SPDX-License-Identifier: MIT-0
// Minimal ReShade.fxh-style header written for refrakt tests.
#pragma once
namespace Mini
{
	texture BackBufferTex : COLOR;
	texture DepthBufferTex : DEPTH;
	sampler BackBuffer { Texture = BackBufferTex; };
	sampler DepthBuffer { Texture = DepthBufferTex; };
	float GetLinearizedDepth(float2 uv)
	{
		float d = tex2Dlod(DepthBuffer, float4(uv, 0, 0)).x * RESHADE_DEPTH_MULTIPLIER;
		const float N = 1.0;
		d /= RESHADE_DEPTH_LINEARIZATION_FAR_PLANE - d * (RESHADE_DEPTH_LINEARIZATION_FAR_PLANE - N);
		return d;
	}
}
void PostProcessVS(in uint id : SV_VertexID, out float4 position : SV_Position, out float2 texcoord : TEXCOORD)
{
	texcoord.x = (id == 2) ? 2.0 : 0.0;
	texcoord.y = (id == 1) ? 2.0 : 0.0;
	position = float4(texcoord * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}

// SPDX-License-Identifier: MIT-0
// Windows-style include path (iMMERSE style: ".\dir\x.fxh").
#include ".\Shaders\Mini.fxh"

float4 BackslashPS(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
	return tex2D(Mini::BackBuffer, uv);
}

technique BackslashInc
{
	pass { VertexShader = PostProcessVS; PixelShader = BackslashPS; }
}

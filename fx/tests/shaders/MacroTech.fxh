// SPDX-License-Identifier: MIT-0
// Technique declared under a macro name the including .fx defines (prod80 LUT-pack style).
#include "Mini.fxh"
float4 MacroTechPS(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
	return float4(tex2D(Mini::BackBuffer, uv).rgb * 0.5, 1.0);
}
technique MT_Technique_Name
{
	pass { VertexShader = PostProcessVS; PixelShader = MacroTechPS; }
}

// SPDX-License-Identifier: MIT-0
#include "Mini.fxh"

uniform float Strength < ui_type = "slider"; ui_min = 0.0; ui_max = 2.0; ui_label = "Strength"; > = 0.5;
uniform float3 TintColor < ui_type = "color"; > = float3(1.0, 0.5, 0.25);
uniform int Mode < ui_type = "combo"; ui_items = "A\0B\0C\0"; > = 1;
uniform bool Invert = false;
uniform float Timer < source = "timer"; >;
uniform int FrameCount < source = "framecount"; >;

float4 TintPS(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
	float3 c = tex2D(Mini::BackBuffer, uv).rgb;
	c = lerp(c, c * TintColor, Strength) + 0.0001 * sin(Timer) + (Mode == 2 ? 0.01 : 0.0);
	if (Invert) c = 1.0 - c;
	return float4(c, 1.0);
}

technique Tint < ui_label = "Tint"; >
{
	pass { VertexShader = PostProcessVS; PixelShader = TintPS; }
}
// technique Commented { }

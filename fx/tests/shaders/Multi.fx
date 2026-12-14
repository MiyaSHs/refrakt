// SPDX-License-Identifier: MIT-0
#include "Mini.fxh"

texture HalfTex { Width = BUFFER_WIDTH / 2; Height = BUFFER_HEIGHT / 2; Format = RGBA16F; MipLevels = 3; };
sampler HalfSamp { Texture = HalfTex; };
texture CountTex { Width = 16; Height = 16; Format = R32F; };
storage2D CountStore { Texture = CountTex; };
sampler CountSamp { Texture = CountTex; };
uniform float FrameTime < source = "frametime"; >;

float4 DownPS(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
	return float4(tex2D(Mini::BackBuffer, uv).rgb, Mini::GetLinearizedDepth(uv));
}
[numthreads(8, 8, 1)]
void FillCS(uint3 id : SV_DispatchThreadID)
{
	tex2Dstore(CountStore, int2(id.xy), float(id.x + id.y) * FrameTime);
}
float4 CombinePS(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
	float4 h = tex2Dlod(HalfSamp, float4(uv, 0, 1));
	return float4(lerp(tex2D(Mini::BackBuffer, uv).rgb, h.rgb, h.a * 0.5) + tex2Dfetch(CountSamp, int2(0, 0)).x * 0.0, 1.0);
}

technique MultiPass
{
	pass Down { VertexShader = PostProcessVS; PixelShader = DownPS; RenderTarget = HalfTex; }
	pass Fill { ComputeShader = FillCS<8, 8>; DispatchSizeX = 2; DispatchSizeY = 2; }
	pass Combine { VertexShader = PostProcessVS; PixelShader = CombinePS; BlendEnable = true; SrcBlend = SRCALPHA; DestBlend = INVSRCALPHA; }
}
technique Second { pass { VertexShader = PostProcessVS; PixelShader = CombinePS; } }

// SPDX-License-Identifier: MIT-0
// Depth MIP atlas for refrakt_gtao: one R32F image of (W + ceil(W/2)) x H.
// MIP 0 at (0,0) (W x H), MIP k >= 1 at (W, sum_{1<=j<k} ceil(H/2^j)) with
// size ceil(W/2^k) x ceil(H/2^k). pc.p[20], pc.p[21] = W, H of MIP 0.
#ifndef GTAO_ATLAS_GLSL
#define GTAO_ATLAS_GLSL
ivec2 atlas_mip_size(int k)
{
    ivec2 s = ivec2(pc.p[20], pc.p[21]);
    return max((s + (1 << k) - 1) >> k, ivec2(1));
}
ivec2 atlas_mip_origin(int k)
{
    if (k == 0) return ivec2(0);
    int y = 0;
    for (int j = 1; j < k; ++j) y += atlas_mip_size(j).y;
    return ivec2(int(pc.p[20]), y);
}
#endif

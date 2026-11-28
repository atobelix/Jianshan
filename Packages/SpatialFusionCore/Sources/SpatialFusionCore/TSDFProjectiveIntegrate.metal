#include <metal_stdlib>
using namespace metal;

struct VoxelCell12BGPU {
    float  tsdf;
    float  weight;
    ushort normalOct;
    ushort color565;
};

struct TSDFParamsGPU {
    float4x4 worldToCam;
    float4   intrinsics;      // (fx, fy, cx, cy)
    float3   camPosWorld;
    float    voxelSize;
    float    sigmaBase;
    float    sigmaLin;
    float    sigmaQuad;
    float    carveWeightScale;
    uint2    depthSize;
    float    frameBaseWeight;
    uint     hasRGB;
};

static inline ushort pack_rgb565(uchar r, uchar g, uchar b) {
    return (ushort(r >> 3) << 11) | (ushort(g >> 2) << 5) | ushort(b >> 3);
}

kernel void tsdf_integrate_chunks_v2(
    device VoxelCell12BGPU*  voxelPool   [[buffer(0)]],
    device const int3*       chunkCoords [[buffer(1)]],
    device const uint*       chunkSlots  [[buffer(2)]],
    constant TSDFParamsGPU&  p           [[buffer(3)]],
    device const float*      depths      [[buffer(4)]],
    device const float*      confidences [[buffer(5)]],
    device const float3*     normals     [[buffer(6)]],
    device const uchar4*     rgbBytes    [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]] // gid.x = localIdx (0..511), gid.y = activeChunkIdx
) {
    uint localIdx = gid.x;
    uint cIdx = gid.y;
    if (localIdx >= 512) return;

    int3 cCoord = chunkCoords[cIdx];
    int lx = int(localIdx & 7);
    int ly = int((localIdx >> 3) & 7);
    int lz = int((localIdx >> 6) & 7);

    float3 worldPos = (float3(cCoord * 8 + int3(lx, ly, lz)) + 0.5f) * p.voxelSize;
    float4 camH = p.worldToCam * float4(worldPos, 1.0f);
    float voxelZ = -camH.z;
    if (voxelZ < 0.22f || voxelZ > 7.5f) return;

    int u = int(round(camH.x * p.intrinsics.x / voxelZ + p.intrinsics.z));
    int v = int(round(-camH.y * p.intrinsics.y / voxelZ + p.intrinsics.w));
    if (u < 1 || u >= int(p.depthSize.x) - 1 || v < 1 || v >= int(p.depthSize.y) - 1) return;

    uint pixIdx = uint(v) * p.depthSize.x + uint(u);
    float measuredZ = depths[pixIdx];
    if (!isfinite(measuredZ) || measuredZ <= 0.22f || measuredZ >= 7.5f) return;

    float pixelConf = confidences[pixIdx];
    if (pixelConf < 0.15f) return;

    // 1. Exact along-ray signed distance (eliminates 1/cos(theta) off-axis distortion)
    float3 camRay = float3(camH.x, camH.y, camH.z);
    float voxelRayDist = length(camRay);
    float rayScale = voxelRayDist / max(voxelZ, 1e-4f);
    float measuredRayDist = measuredZ * rayScale;
    float sdf = measuredRayDist - voxelRayDist;

    // 2. Voxblox-style depth-adaptive truncation & inverse-variance weighting
    float sigmaZ = max(p.sigmaBase, p.sigmaLin * measuredZ + p.sigmaQuad * measuredZ * measuredZ);
    float trunc = max(3.0f * p.voxelSize, 2.5f * sigmaZ);
    if (sdf < -trunc) return;

    // 3. Smoothed depth-normal incidence gate
    float3 viewDir = normalize(camRay);
    float3 surfNormal = normals[pixIdx];
    float nLen = length(surfNormal);
    float cosInc = (nLen > 1e-3f) ? abs(dot(surfNormal / nLen, -viewDir)) : 1.0f;
    if (cosInc < 0.22f) return;

    float invVarW = 1.0f / max(sigmaZ * sigmaZ * 100.0f, 0.04f);
    float obsW = p.frameBaseWeight * pixelConf * (cosInc * cosInc) * invVarW;

    // 4. Confidence-gated low-weight free-space carving (prevents monocular far-depth erosion)
    if (sdf > trunc) {
        if (pixelConf < 0.72f) return;
        obsW *= p.carveWeightScale;
    }

    float normTSDF = clamp(sdf / trunc, -1.0f, 1.0f);
    uint slot = chunkSlots[cIdx] * 512 + localIdx;
    VoxelCell12BGPU vox = voxelPool[slot];
    float newW = min(vox.weight + obsW, 128.0f);
    vox.tsdf = (vox.tsdf * vox.weight + normTSDF * obsW) / max(newW, 1e-5f);
    vox.weight = newW;
    if (p.hasRGB != 0 && abs(sdf) <= p.voxelSize * 1.5f) {
        uchar4 c = rgbBytes[pixIdx];
        vox.color565 = pack_rgb565(c.r, c.g, c.b);
    }
    voxelPool[slot] = vox;
}

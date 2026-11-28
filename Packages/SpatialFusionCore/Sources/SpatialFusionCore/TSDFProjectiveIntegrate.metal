#include <metal_stdlib>
using namespace metal;

struct VoxelCell12BGPU {
    float  tsdf;
    float  weight;
    ushort normalOct;
    ushort color565;
};

static_assert(sizeof(VoxelCell12BGPU) == 12, "VoxelCell12BGPU must match Swift 12-byte layout");

struct TSDFParamsGPU {
    float4x4 worldToCam;
    float4   intrinsics;      // (fx, fy, cx, cy)
    float    voxelSize;
    float    sigmaBase;
    float    sigmaLin;
    float    sigmaQuad;
    float    carveWeightScale;
    float    frameBaseWeight;
    uint2    depthSize;
    uint     hasRGB;
    uint     pad0;
    uint     pad1;
    uint     pad2;
};

struct NormalParamsGPU {
    float4 intrinsics; // (fx, fy, cx, cy)
    uint2  depthSize;
};

static inline ushort pack_rgb565(uchar r, uchar g, uchar b) {
    return (ushort(r >> 3) << 11) | (ushort(g >> 2) << 5) | ushort(b >> 3);
}

static inline float smoothDepthAt(device const float* depths, uint w, int cx, int cy) {
    float c = depths[uint(cy) * w + uint(cx)];
    if (c <= 0.22f) return 0.0f;
    float sum = 0.0f, n = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float v = depths[uint(cy + dy) * w + uint(cx + dx)];
            if (v > 0.22f && fabs(v - c) < 0.08f * c) {
                sum += v;
                n += 1.0f;
            }
        }
    }
    return n > 0.0f ? (sum / n) : c;
}

/// GPU 3x3 edge-preserving depth smoothing + camera-space surface normal kernel (Review B10).
kernel void compute_smoothed_depth_normals(
    device const float*       depths  [[buffer(0)]],
    device float3*            normals [[buffer(1)]],
    constant NormalParamsGPU& p       [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = p.depthSize.x, h = p.depthSize.y;
    if (gid.x >= w || gid.y >= h) return;
    uint idx = gid.y * w + gid.x;
    if (gid.x < 2 || gid.x >= w - 2 || gid.y < 2 || gid.y >= h - 2) {
        normals[idx] = float3(0.0f, 0.0f, 1.0f);
        return;
    }

    int x = int(gid.x), y = int(gid.y);
    float z  = smoothDepthAt(depths, w, x, y);
    float zL = smoothDepthAt(depths, w, x - 1, y);
    float zR = smoothDepthAt(depths, w, x + 1, y);
    float zU = smoothDepthAt(depths, w, x, y - 1);
    float zD = smoothDepthAt(depths, w, x, y + 1);
    if (z <= 0.22f || zL <= 0.22f || zR <= 0.22f || zU <= 0.22f || zD <= 0.22f) {
        normals[idx] = float3(0.0f, 0.0f, 1.0f);
        return;
    }

    float invFx = 1.0f / max(p.intrinsics.x, 1.0f);
    float invFy = 1.0f / max(p.intrinsics.y, 1.0f);
    float3 pL = float3((float(x - 1) - p.intrinsics.z) * zL * invFx, -(float(y) - p.intrinsics.w) * zL * invFy, -zL);
    float3 pR = float3((float(x + 1) - p.intrinsics.z) * zR * invFx, -(float(y) - p.intrinsics.w) * zR * invFy, -zR);
    float3 pU = float3((float(x) - p.intrinsics.z) * zU * invFx, -(float(y - 1) - p.intrinsics.w) * zU * invFy, -zU);
    float3 pD = float3((float(x) - p.intrinsics.z) * zD * invFx, -(float(y + 1) - p.intrinsics.w) * zD * invFy, -zD);
    float3 n = cross(pR - pL, pU - pD);
    float len = length(n);
    normals[idx] = (len > 1e-6f) ? (n / len) : float3(0.0f, 0.0f, 1.0f);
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
    uint2 gid [[thread_position_in_grid]]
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

    // 1. Exact along-ray signed distance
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
    if (cosInc < 0.16f) return;

    float invVarW = clamp(1.0f / max(sigmaZ * sigmaZ * 100.0f, 0.25f), 0.75f, 4.0f);
    float effCos = max(cosInc, 0.35f);
    float obsW = p.frameBaseWeight * pixelConf * effCos * invVarW;

    // 4. Gentle free-space carving to erase drifted foreground ghost layers without punching through surfaces
    if (sdf > trunc) {
        if (pixelConf < 0.45f) return;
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

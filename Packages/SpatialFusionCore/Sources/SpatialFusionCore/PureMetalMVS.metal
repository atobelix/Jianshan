#include <metal_stdlib>
using namespace metal;

// Pure-Metal Multi-View Stereo kernels (Apple5 / A12+ compatible, zero Apple7 SIMD-group intrinsics).
// Implements Improved 5x5 Census Transform, Bilinear Sub-Pixel Multi-View Plane-Sweep Cost Volume,
// Edge-Preserving Spatial Cost Aggregation, Sub-Pixel Winner-Take-All Depth, and 3x3 Consistency Filter.

struct MVSCensusParams {
    uint width;
    uint height;
};

struct MVSSweepParams {
    uint width;
    uint height;
    uint numDepths;
    uint numRefs;
    float fx;
    float fy;
    float cx;
    float cy;
};

// Per-reference view transform packed as 16 floats:
// [0..8]  = R_rel (row-major 3x3, OpenCV target-cam -> ref-cam)
// [9..11] = t_rel (3, OpenCV target-cam -> ref-cam)
// [12..15]= ref intrinsics (fx, fy, cx, cy)
struct MVSRefView {
    float r00, r01, r02;
    float r10, r11, r12;
    float r20, r21, r22;
    float tx, ty, tz;
    float fx, fy, cx, cy;
};

struct MVSConsistencyParams {
    uint width;
    uint height;
    uint numNeighbors;
    uint minConsistent;
    float maxRelError;
    float fx;
    float fy;
    float cx;
    float cy;
};

// 1. Improved 5x5 Census Transform (25 bits comparing each pixel against the 5x5 mean)
kernel void mvs_census_5x5(
    device const uchar* luma [[buffer(0)]],
    device uint* censusOut [[buffer(1)]],
    constant MVSCensusParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    int x = int(gid.x);
    int y = int(gid.y);
    int w = int(p.width);
    int h = int(p.height);

    float win[25];
    float sum = 0.0f;
    int idx = 0;
    for (int dy = -2; dy <= 2; ++dy) {
        int sy = clamp(y + dy, 0, h - 1);
        for (int dx = -2; dx <= 2; ++dx) {
            int sx = clamp(x + dx, 0, w - 1);
            float v = float(luma[sy * w + sx]);
            win[idx++] = v;
            sum += v;
        }
    }
    float mean = sum * 0.04f;
    uint bits = 0u;
    for (int i = 0; i < 25; ++i) {
        if (win[i] >= mean) {
            bits |= (1u << uint(i));
        }
    }
    censusOut[y * w + x] = bits;
}

// 2. Bilinear Sub-Pixel Multi-View Plane-Sweep Census Cost Volume ([H, W, K] uchar in 0..250 = 10x Hamming)
kernel void mvs_plane_sweep_cost(
    device const uint* targetCensus [[buffer(0)]],
    device const uint* refCensuses [[buffer(1)]],
    device const MVSRefView* refs [[buffer(2)]],
    device const float* depths [[buffer(3)]],
    device uchar* costVolume [[buffer(4)]],
    constant MVSSweepParams& p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height || gid.z >= p.numDepths) return;
    uint pixIdx = gid.y * p.width + gid.x;
    uint cTarget = targetCensus[pixIdx];
    float z = depths[gid.z];

    float rx = (float(gid.x) - p.cx) / p.fx * z;
    float ry = (float(gid.y) - p.cy) / p.fy * z;
    float rz = z;

    uint stride = p.width * p.height;
    float best1 = 25.0f;
    float best2 = 25.0f;
    uint validCount = 0u;

    for (uint m = 0u; m < p.numRefs; ++m) {
        MVSRefView rv = refs[m];
        float px = rv.r00 * rx + rv.r01 * ry + rv.r02 * rz + rv.tx;
        float py = rv.r10 * rx + rv.r11 * ry + rv.r12 * rz + rv.ty;
        float pz = rv.r20 * rx + rv.r21 * ry + rv.r22 * rz + rv.tz;
        if (pz <= 0.1f) continue;

        float uf = rv.fx * (px / pz) + rv.cx;
        float vf = rv.fy * (py / pz) + rv.cy;
        int u0 = int(floor(uf));
        int v0 = int(floor(vf));
        if (u0 < 2 || u0 >= int(p.width) - 3 || v0 < 2 || v0 >= int(p.height) - 3) continue;

        float fu = uf - float(u0);
        float fv = vf - float(v0);
        uint refBase = m * stride;
        uint row0 = refBase + uint(v0) * p.width + uint(u0);
        uint row1 = row0 + p.width;

        float d00 = float(popcount(cTarget ^ refCensuses[row0]));
        float d10 = float(popcount(cTarget ^ refCensuses[row0 + 1u]));
        float d01 = float(popcount(cTarget ^ refCensuses[row1]));
        float d11 = float(popcount(cTarget ^ refCensuses[row1 + 1u]));
        float dist = mix(mix(d00, d10, fu), mix(d01, d11, fu), fv);

        if (dist < best1) {
            best2 = best1;
            best1 = dist;
        } else if (dist < best2) {
            best2 = dist;
        }
        validCount++;
    }

    float outCost = 25.0f;
    if (validCount >= 2u) {
        outCost = 0.5f * (best1 + best2);
    } else if (validCount == 1u) {
        outCost = best1;
    }
    costVolume[pixIdx * p.numDepths + gid.z] = uchar(clamp(outCost * 10.0f, 0.0f, 250.0f));
}

// 3. Edge-Preserving 5x5 Spatial Cost Aggregation (A12-native bilateral filter)
kernel void mvs_cost_aggregate_5x5(
    device const uchar* costIn [[buffer(0)]],
    device const uchar* luma [[buffer(1)]],
    device ushort* costOut [[buffer(2)]],
    constant MVSSweepParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height || gid.z >= p.numDepths) return;
    int x = int(gid.x);
    int y = int(gid.y);
    int w = int(p.width);
    int h = int(p.height);
    uint k = gid.z;
    uint K = p.numDepths;

    float centerLuma = float(luma[y * w + x]);
    float wSum = 0.0f;
    float cSum = 0.0f;

    for (int dy = -2; dy <= 2; ++dy) {
        int sy = clamp(y + dy, 0, h - 1);
        for (int dx = -2; dx <= 2; ++dx) {
            int sx = clamp(x + dx, 0, w - 1);
            int nIdx = sy * w + sx;
            float diff = abs(float(luma[nIdx]) - centerLuma);
            float wt = exp(-diff * 0.055f) * (1.0f / (1.0f + 0.14f * float(dx * dx + dy * dy)));
            // costIn is stored as 10x Hamming (0..250)
            cSum += wt * (float(costIn[uint(nIdx) * K + k]) * 0.1f);
            wSum += wt;
        }
    }
    float avg = (wSum > 1e-4f) ? (cSum / wSum) : 25.0f;
    costOut[(uint(y * w + x)) * K + k] = ushort(clamp(avg * 256.0f, 0.0f, 65535.0f));
}

// 4. Sub-Pixel Parabolic Winner-Take-All Depth + Uniqueness Confidence Filter
kernel void mvs_wta_depth(
    device const ushort* costAgg [[buffer(0)]],
    device const float* depths [[buffer(1)]],
    device float* depthOut [[buffer(2)]],
    device float* confOut [[buffer(3)]],
    constant MVSSweepParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    uint pixIdx = gid.y * p.width + gid.x;
    uint K = p.numDepths;
    uint base = pixIdx * K;

    uint bestK = 0u;
    ushort bestC = 65535u;
    for (uint k = 0u; k < K; ++k) {
        ushort c = costAgg[base + k];
        if (c < bestC) {
            bestC = c;
            bestK = k;
        }
    }

    // Reject unmatched / high-cost pixels (> 10.0 Hamming out of 25; random noise averages 12.5)
    if (bestC > 2560u || bestK == 0u || bestK + 1u >= K) {
        depthOut[pixIdx] = 0.0f;
        confOut[pixIdx] = 0.0f;
        return;
    }

    // Uniqueness check against second minimum outside [bestK-2, bestK+2]
    ushort secondC = 65535u;
    for (uint k = 0u; k < K; ++k) {
        if (k + 2u >= bestK && k <= bestK + 2u) continue;
        ushort c = costAgg[base + k];
        if (c < secondC) secondC = c;
    }

    float bestF = max(float(bestC), 1.0f);
    float ratio = (float(secondC) - float(bestC)) / bestF;
    if (ratio < 0.055f) {
        depthOut[pixIdx] = 0.0f;
        confOut[pixIdx] = 0.0f;
        return;
    }

    // Parabolic sub-pixel interpolation in inverse-depth index space
    float cL = float(costAgg[base + bestK - 1u]);
    float c0 = float(bestC);
    float cR = float(costAgg[base + bestK + 1u]);
    float denom = 2.0f * (cL - 2.0f * c0 + cR);
    float delta = (abs(denom) > 1e-3f) ? clamp((cL - cR) / denom, -0.5f, 0.5f) : 0.0f;

    float invZ0 = 1.0f / depths[bestK];
    float invZNeighbor = (delta >= 0.0f) ? (1.0f / depths[bestK + 1u]) : (1.0f / depths[bestK - 1u]);
    float invZ = mix(invZ0, invZNeighbor, abs(delta));
    float z = 1.0f / max(invZ, 1e-4f);

    depthOut[pixIdx] = z;
    confOut[pixIdx] = clamp(ratio * 3.0f, 0.15f, 1.0f);
}

// 5. Multi-View Geometric Depth Consistency Filter with 3x3 tolerance (eliminates floating air outliers)
kernel void mvs_consistency_filter(
    device const float* targetDepth [[buffer(0)]],
    device const float* targetConf [[buffer(1)]],
    device const float* neighborDepths [[buffer(2)]],
    device const MVSRefView* neighbors [[buffer(3)]],
    device float* filteredDepth [[buffer(4)]],
    device float* filteredConf [[buffer(5)]],
    constant MVSConsistencyParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    uint pixIdx = gid.y * p.width + gid.x;
    float z = targetDepth[pixIdx];
    float conf = targetConf[pixIdx];
    if (z <= 0.12f || conf <= 0.0f) {
        filteredDepth[pixIdx] = 0.0f;
        filteredConf[pixIdx] = 0.0f;
        return;
    }

    float rx = (float(gid.x) - p.cx) / p.fx * z;
    float ry = (float(gid.y) - p.cy) / p.fy * z;
    float rz = z;

    uint stride = p.width * p.height;
    uint consistentCount = 0u;
    float zSum = z;

    for (uint m = 0u; m < p.numNeighbors; ++m) {
        MVSRefView nb = neighbors[m];
        float px = nb.r00 * rx + nb.r01 * ry + nb.r02 * rz + nb.tx;
        float py = nb.r10 * rx + nb.r11 * ry + nb.r12 * rz + nb.ty;
        float pz = nb.r20 * rx + nb.r21 * ry + nb.r22 * rz + nb.tz;
        if (pz <= 0.12f) continue;

        int u = int(round(nb.fx * (px / pz) + nb.cx));
        int v = int(round(nb.fy * (py / pz) + nb.cy));
        if (u < 1 || u >= int(p.width) - 1 || v < 1 || v >= int(p.height) - 1) continue;

        // Check 3x3 neighborhood around projected pixel to tolerate sub-pixel discretization
        float bestErr = 1e9f;
        float bestNbZ = 0.0f;
        uint base = m * stride;
        for (int dy = -1; dy <= 1; ++dy) {
            uint row = base + uint(v + dy) * p.width;
            for (int dx = -1; dx <= 1; ++dx) {
                float nbZ = neighborDepths[row + uint(u + dx)];
                if (nbZ <= 0.12f) continue;
                float err = abs(nbZ - pz) / max(pz, 0.15f);
                if (err < bestErr) {
                    bestErr = err;
                    bestNbZ = nbZ;
                }
            }
        }

        if (bestErr <= p.maxRelError && bestNbZ > 0.12f) {
            consistentCount++;
            zSum += z * (bestNbZ / pz);
        }
    }

    if (consistentCount >= p.minConsistent) {
        filteredDepth[pixIdx] = zSum / float(consistentCount + 1u);
        filteredConf[pixIdx] = clamp(conf + 0.15f * float(consistentCount), 0.25f, 1.0f);
    } else {
        filteredDepth[pixIdx] = 0.0f;
        filteredConf[pixIdx] = 0.0f;
    }
}

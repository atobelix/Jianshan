#include <metal_stdlib>
using namespace metal;

struct SweepUniformsGPU {
    uint width;
    uint height;
    uint neighborCount;
    uint numHypotheses;
    float4 refIntrinsics; // (fx, fy, cx, cy)
    float halfBandFraction;
    float priorRegularization;
    float pad0;
    float pad1;
};

struct NeighborParamsGPU {
    float4x4 relTransform;
    float4 intrinsics;
    uint width;
    uint height;
    uint pad0;
    uint pad1;
};

static inline float sample_nb_luma(
    device const float* nbLuma,
    uint offset,
    uint w,
    uint h,
    float u,
    float v
) {
    int x0 = clamp(int(floor(u)), 0, int(w) - 2);
    int y0 = clamp(int(floor(v)), 0, int(h) - 2);
    float fx = clamp(u - float(x0), 0.0f, 1.0f);
    float fy = clamp(v - float(y0), 0.0f, 1.0f);
    float l00 = nbLuma[offset + uint(y0) * w + uint(x0)];
    float l10 = nbLuma[offset + uint(y0) * w + uint(x0 + 1)];
    float l01 = nbLuma[offset + uint(y0 + 1) * w + uint(x0)];
    float l11 = nbLuma[offset + uint(y0 + 1) * w + uint(x0 + 1)];
    return mix(mix(l00, l10, fx), mix(l01, l11, fx), fy);
}

kernel void narrow_band_plane_sweep(
    device const float*            refLuma    [[buffer(0)]],
    device const float*            priorDepth [[buffer(1)]],
    device const float*            nbLuma     [[buffer(2)]],
    device const uint*             nbOffsets  [[buffer(3)]],
    device const NeighborParamsGPU* nbParams  [[buffer(4)]],
    constant SweepUniformsGPU&     u          [[buffer(5)]],
    device float*                  outDepth   [[buffer(6)]],
    device float*                  outConf    [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    uint idx = gid.y * u.width + gid.x;
    if (gid.x < 2 || gid.x >= u.width - 2 || gid.y < 2 || gid.y >= u.height - 2) {
        outDepth[idx] = 0.0f;
        outConf[idx] = 0.0f;
        return;
    }

    float z0 = priorDepth[idx];
    if (!isfinite(z0) || z0 <= 0.22f || z0 >= 7.5f) {
        outDepth[idx] = 0.0f;
        outConf[idx] = 0.0f;
        return;
    }

    float refPatch[9];
    float meanR = 0.0f;
    int k = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float val = refLuma[uint(int(gid.y) + dy) * u.width + uint(int(gid.x) + dx)];
            refPatch[k++] = val;
            meanR += val;
        }
    }
    meanR /= 9.0f;
    float varR = 0.0f;
    for (int i = 0; i < 9; ++i) {
        refPatch[i] -= meanR;
        varR += refPatch[i] * refPatch[i];
    }

    if (varR < 1.2e-4f || u.neighborCount == 0) {
        outDepth[idx] = z0;
        outConf[idx] = 0.55f;
        return;
    }
    float invStdR = rsqrt(varR);
    float rx = (float(gid.x) - u.refIntrinsics.z) / u.refIntrinsics.x;
    float ry = -(float(gid.y) - u.refIntrinsics.w) / u.refIntrinsics.y;

    float scores[32];
    uint nHyp = min(u.numHypotheses, 32u);
    uint bestIdx = nHyp / 2;
    float bestScore = -2.0f;

    for (uint hIdx = 0; hIdx < nHyp; ++hIdx) {
        float frac = (float(hIdx) / float(nHyp - 1)) * 2.0f - 1.0f;
        float delta = frac * u.halfBandFraction;
        float zCand = z0 * (1.0f + delta);
        float4 pCam = float4(rx * zCand, ry * zCand, -zCand, 1.0f);

        float top1 = -1.0f;
        float top2 = -1.0f;
        uint hits = 0;

        for (uint nbIdx = 0; nbIdx < u.neighborCount; ++nbIdx) {
            NeighborParamsGPU nb = nbParams[nbIdx];
            float4 pNb = nb.relTransform * pCam;
            float zNb = -pNb.z;
            if (zNb <= 0.20f) continue;
            float uNb = pNb.x * nb.intrinsics.x / zNb + nb.intrinsics.z;
            float vNb = -pNb.y * nb.intrinsics.y / zNb + nb.intrinsics.w;
            if (uNb < 1.5f || uNb >= float(nb.width - 2) || vNb < 1.5f || vNb >= float(nb.height - 2)) continue;

            float nbPatch[9];
            float meanN = 0.0f;
            int p = 0;
            uint off = nbOffsets[nbIdx];
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    float lv = sample_nb_luma(nbLuma, off, nb.width, nb.height, uNb + float(dx), vNb + float(dy));
                    nbPatch[p++] = lv;
                    meanN += lv;
                }
            }
            meanN /= 9.0f;
            float varN = 0.0f;
            float dotRN = 0.0f;
            for (int i = 0; i < 9; ++i) {
                float d = nbPatch[i] - meanN;
                varN += d * d;
                dotRN += refPatch[i] * d;
            }
            if (varN <= 1e-5f) continue;
            float zncc = dotRN * invStdR * rsqrt(varN);
            hits += 1;
            if (zncc > top1) {
                top2 = top1;
                top1 = zncc;
            } else if (zncc > top2) {
                top2 = zncc;
            }
        }

        if (hits == 0) {
            scores[hIdx] = -1.0f;
            continue;
        }
        float photoScore = (hits >= 2) ? (0.5f * (top1 + top2)) : top1;
        float totalScore = photoScore - u.priorRegularization * (delta * delta);
        scores[hIdx] = totalScore;
        if (totalScore > bestScore) {
            bestScore = totalScore;
            bestIdx = hIdx;
        }
    }

    float refinedIdx = float(bestIdx);
    if (bestIdx > 0 && bestIdx < nHyp - 1) {
        float sL = scores[bestIdx - 1];
        float sC = scores[bestIdx];
        float sR = scores[bestIdx + 1];
        float denom = sL - 2.0f * sC + sR;
        if (denom < -1e-5f) {
            refinedIdx += clamp(0.5f * (sL - sR) / denom, -0.5f, 0.5f);
        }
    }
    float finalDelta = ((refinedIdx / float(nHyp - 1)) * 2.0f - 1.0f) * u.halfBandFraction;
    if (bestScore > 0.35f) {
        outDepth[idx] = z0 * (1.0f + finalDelta);
        outConf[idx] = clamp((bestScore + 0.25f) / 1.15f, 0.55f, 1.0f);
    } else {
        outDepth[idx] = z0;
        outConf[idx] = 0.50f;
    }
}

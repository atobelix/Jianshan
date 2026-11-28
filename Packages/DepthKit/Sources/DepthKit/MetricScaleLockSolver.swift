import Foundation
import Accelerate
import simd
import JianshanDomain

/// Input observation for one keyframe in global nonlinear scale locking.
public struct ScaleLockFrameInput: Sendable {
    public let frameIndex: Int
    public let disparity: DisparityMap
    public let camToWorld: simd_float4x4
    public let worldToCam: simd_float4x4
    /// Scaled intrinsics `(fx, fy, cx, cy)` in disparity map pixel coordinates.
    public let fx: Float
    public let fy: Float
    public let cx: Float
    public let cy: Float

    public init(
        frameIndex: Int,
        disparity: DisparityMap,
        camToWorld: simd_float4x4,
        intrinsics: simd_float3x3
    ) {
        self.frameIndex = frameIndex
        self.disparity = disparity
        self.camToWorld = camToWorld
        self.worldToCam = camToWorld.inverse
        let sx = Float(disparity.width) / Float(max(1, disparity.sensorWidth))
        let sy = Float(disparity.height) / Float(max(1, disparity.sensorHeight))
        self.fx = intrinsics.columns.0.x * sx
        self.fy = intrinsics.columns.1.y * sy
        self.cx = intrinsics.columns.2.x * sx
        self.cy = intrinsics.columns.2.y * sy
    }
}

/// Output of global nonlinear Levenberg-Marquardt scale locking.
public struct ScaleLockSolution: Sendable {
    /// Per-frame `(alpha, beta)` where `1/z = alpha * d_rel + beta` (`beta` in m^-1).
    public let params: [(alpha: Double, beta: Double)]
    public let confidenceTier: ScaleConfidenceTier
    public let verificationRMSMeters: Double
    public let initialObjective: Double
    public let finalObjective: Double
    public let lmIterations: Int
    /// Optional Phase 0 diagnostic CSV rows (`frameIdx,alpha,beta,anchorCount,medianErrorMeters`).
    public let diagnosticCSV: String
}

/// Global nonlinear Levenberg-Marquardt scale-shift solver (RFC v2.0 §5.2.2, Review Items R1/R2/S3.5).
/// - Completely eliminates TSDF self-bootstrap drift.
/// - Stage 1A: Ridge-regularized Huber IRLS per-frame initialization (`beta` bounded in [-0.35, +0.50] m^-1).
/// - Stage 1B: Nonlinear LM over all `2K <= 128` variables `(alpha_k, beta_k)` with analytical Jacobians
///   re-linearized at each outer IRLS step and solved via Accelerate LAPACK `sposv_`.
public enum MetricScaleLockSolver {
    public struct CrossFrameSample: Sendable {
        public let i: Int
        public let j: Int
        public let dI: Double
        public let rayI: SIMD3<Double>   // K_i^-1 * [u, v, 1] in ARKit camera convention (x, -y, -1)
        public let rotIJ: simd_double3x3
        public let transIJ: SIMD3<Double>
        public let fxJ: Double
        public let fyJ: Double
        public let cxJ: Double
        public let cyJ: Double
        public let weight: Double

        public init(
            i: Int, j: Int, dI: Double, rayI: SIMD3<Double>,
            rotIJ: simd_double3x3, transIJ: SIMD3<Double>,
            fxJ: Double, fyJ: Double, cxJ: Double, cyJ: Double,
            weight: Double
        ) {
            self.i = i; self.j = j; self.dI = dI; self.rayI = rayI
            self.rotIJ = rotIJ; self.transIJ = transIJ
            self.fxJ = fxJ; self.fyJ = fyJ; self.cxJ = cxJ; self.cyJ = cyJ
            self.weight = weight
        }
    }

    /// Stage 1A: Single-frame ridge-regularized Huber IRLS (`1/z = alpha * d + beta`, `beta` in m^-1).
    public static func solveSingleFrameRegularizedHuber(
        pairs: [(rel: Double, invZ: Double, weight: Double)],
        lambdaBeta: Double = 0.02,
        huberDelta: Double = 0.08
    ) -> (alpha: Double, beta: Double)? {
        guard pairs.count >= 4 else { return nil }
        var weights = pairs.map { max(0.05, $0.weight) }
        var alpha = 1.0
        var beta = 0.0

        for _ in 0..<5 {
            var sDD = 0.0, sD = 0.0, s1 = 0.0
            var sDY = 0.0, sY = 0.0
            for idx in pairs.indices {
                let w = weights[idx]
                let d = pairs[idx].rel
                let y = pairs[idx].invZ
                sDD += w * d * d
                sD += w * d
                s1 += w
                sDY += w * d * y
                sY += w * y
            }
            // Add ridge regularization on beta (m^-1) to prevent near-field coplanar collapse
            let a00 = sDD + 1e-6
            let a01 = sD
            let a11 = s1 + lambdaBeta
            let det = a00 * a11 - a01 * a01
            guard det > 1e-12 else { return nil }

            let nextA = (a11 * sDY - a01 * sY) / det
            let nextB = (-a01 * sDY + a00 * sY) / det
            guard nextA.isFinite, nextB.isFinite, nextA > 1e-5 else { return nil }
            alpha = nextA
            beta = min(max(nextB, -0.35), 0.50)

            for idx in pairs.indices {
                let r = abs(alpha * pairs[idx].rel + beta - pairs[idx].invZ)
                let hW = r <= huberDelta ? 1.0 : (huberDelta / max(r, 1e-6))
                weights[idx] = max(0.05, pairs[idx].weight) * hW
            }
        }
        return (alpha, beta)
    }

    /// Full Stage 1A + Stage 1B nonlinear Levenberg-Marquardt joint scale solver.
    public static func solveGlobal(
        frames: [ScaleLockFrameInput],
        priors: ScalePriorBundle,
        maxFramesForJointSolve: Int = 64
    ) -> ScaleLockSolution {
        let totalCount = frames.count
        guard totalCount > 0 else {
            return ScaleLockSolution(
                params: [],
                confidenceTier: .tierD,
                verificationRMSMeters: 0.25,
                initialObjective: 0,
                finalObjective: 0,
                lmIterations: 0,
                diagnosticCSV: "frameIdx,alpha,beta,anchorCount,medianErrorMeters\n"
            )
        }

        // Uniformly subsample frames when totalCount > maxFramesForJointSolve (preserves full trajectory coverage)
        let sampledIndices: [Int]
        if totalCount <= maxFramesForJointSolve {
            sampledIndices = Array(0..<totalCount)
        } else {
            let cap = max(2, maxFramesForJointSolve)
            sampledIndices = (0..<cap).map { i in
                min(totalCount - 1, Int((Double(i) * Double(totalCount - 1) / Double(cap - 1)).rounded()))
            }
        }
        let sampledFrames = sampledIndices.map { frames[$0] }
        let count = sampledFrames.count

        // 1. Collect per-frame anchor pairs from baseline-weighted ARKit stable anchors (full Double projection)
        var framePairs: [[(rel: Double, invZ: Double, weight: Double)]] = Array(repeating: [], count: count)
        var totalGoodAnchors = 0
        var seenAnchorIDs = Set<UInt64>()

        for k in 0..<count {
            let f = sampledFrames[k]
            let w = f.disparity.width, h = f.disparity.height
            var pairs: [(rel: Double, invZ: Double, weight: Double)] = []
            for anchor in priors.anchors where anchor.position.count == 3 {
                let camH = f.worldToCam * SIMD4<Float>(Float(anchor.position[0]), Float(anchor.position[1]), Float(anchor.position[2]), 1.0)
                let zM = Double(-camH.z)
                guard zM > 0.22 && zM < 8.0 else { continue }
                let u = Double(camH.x) * Double(f.fx) / zM + Double(f.cx)
                let v = -Double(camH.y) * Double(f.fy) / zM + Double(f.cy)
                guard u >= 2.0 && u < Double(w - 2) && v >= 2.0 && v < Double(h - 2) else { continue }
                let dRel = Double(sampleBilinear(f.disparity, u: Float(u), v: Float(v)))
                if dRel.isFinite && dRel > 1e-4 {
                    pairs.append((dRel, 1.0 / zM, Double(max(0.1, anchor.weight))))
                    seenAnchorIDs.insert(anchor.id)
                }
            }
            framePairs[k] = pairs
            totalGoodAnchors += pairs.count
        }

        // 2. Stage 1A: Initialize per-frame (alpha_k, beta_k)
        var params: [(alpha: Double, beta: Double)] = Array(repeating: (1.0, 0.0), count: count)
        var validMask = [Bool](repeating: false, count: count)
        for k in 0..<count {
            if let sol = solveSingleFrameRegularizedHuber(pairs: framePairs[k]) {
                params[k] = sol
                validMask[k] = true
            }
        }
        // Fallback fill for any anchor-sparse frame from nearest valid neighbor
        let firstValid = validMask.firstIndex(of: true).map { params[$0] } ?? (1.0, 0.0)
        for k in 0..<count where !validMask[k] {
            var nearest = firstValid
            for dist in 1..<count {
                if k - dist >= 0 && validMask[k - dist] { nearest = params[k - dist]; break }
                if k + dist < count && validMask[k + dist] { nearest = params[k + dist]; break }
            }
            params[k] = nearest
        }

        // 3. Build cross-frame overlap samples for Stage 1B nonlinear LM (co-visibility > 35% gate + high-gradient selection)
        var crossSamples: [CrossFrameSample] = []
        for i in 0..<count {
            let fi = sampledFrames[i]
            let wi = fi.disparity.width, hi = fi.disparity.height
            let (ai0, bi0) = params[i]
            let neighbors = [i - 2, i - 1, i + 1, i + 2].filter { $0 >= 0 && $0 < count && $0 != i }
            for j in neighbors {
                let fj = sampledFrames[j]
                let relMat = fj.worldToCam * fi.camToWorld
                let baseline = simd_length(SIMD3<Float>(relMat.columns.3.x, relMat.columns.3.y, relMat.columns.3.z))
                guard baseline >= 0.03 && baseline <= 1.8 else { continue }
                let rotIJ = simd_double3x3(columns: (
                    SIMD3<Double>(Double(relMat.columns.0.x), Double(relMat.columns.0.y), Double(relMat.columns.0.z)),
                    SIMD3<Double>(Double(relMat.columns.1.x), Double(relMat.columns.1.y), Double(relMat.columns.1.z)),
                    SIMD3<Double>(Double(relMat.columns.2.x), Double(relMat.columns.2.y), Double(relMat.columns.2.z))
                ))
                let transIJ = SIMD3<Double>(Double(relMat.columns.3.x), Double(relMat.columns.3.y), Double(relMat.columns.3.z))

                let stepX = max(2, wi / 8)
                let stepY = max(2, hi / 8)
                var pairCandidates: [CrossFrameSample] = []
                var tested = 0
                var covisible = 0

                for ty in stride(from: stepY, to: hi - stepY, by: stepY) {
                    for tx in stride(from: stepX, to: wi - stepX, by: stepX) {
                        // Pick highest non-edge disparity gradient pixel inside each local tile
                        var bestX = tx, bestY = ty
                        var bestGrad: Float = -1.0
                        let yLo = max(1, ty - stepY / 2), yHi = min(hi - 2, ty + stepY / 2)
                        let xLo = max(1, tx - stepX / 2), xHi = min(wi - 2, tx + stepX / 2)
                        let subStep = max(1, min(stepX, stepY) / 4)
                        for py in stride(from: yLo, through: yHi, by: subStep) {
                            for px in stride(from: xLo, through: xHi, by: subStep) {
                                let dC = fi.disparity.values[py * wi + px]
                                guard dC.isFinite && dC > 1e-4 else { continue }
                                let gx = abs(fi.disparity.values[py * wi + (px + 1)] - fi.disparity.values[py * wi + (px - 1)])
                                let gy = abs(fi.disparity.values[(py + 1) * wi + px] - fi.disparity.values[(py - 1) * wi + px])
                                let grad = gx + gy
                                // Reject sharp depth discontinuities (flying edges) while preferring textured slopes
                                if grad < dC * 0.25 && grad > bestGrad {
                                    bestGrad = grad
                                    bestX = px
                                    bestY = py
                                }
                            }
                        }

                        let dI = Double(fi.disparity.values[bestY * wi + bestX])
                        guard dI.isFinite && dI > 1e-4 else { continue }
                        tested += 1

                        let rx = (Double(bestX) - Double(fi.cx)) / Double(fi.fx)
                        let ry = -(Double(bestY) - Double(fi.cy)) / Double(fi.fy)
                        let rayI = SIMD3<Double>(rx, ry, -1.0)
                        let invZi = ai0 * dI + bi0
                        if invZi > 0.12 && invZi < 4.5 {
                            let pCamJ = rotIJ * (rayI / invZi) + transIJ
                            let zJ = -pCamJ.z
                            if zJ > 0.22 && zJ < 8.0 {
                                let uJ = pCamJ.x * Double(fj.fx) / zJ + Double(fj.cx)
                                let vJ = -pCamJ.y * Double(fj.fy) / zJ + Double(fj.cy)
                                if uJ >= 1.5 && uJ < Double(fj.disparity.width - 2) &&
                                   vJ >= 1.5 && vJ < Double(fj.disparity.height - 2) {
                                    covisible += 1
                                }
                            }
                        }

                        pairCandidates.append(CrossFrameSample(
                            i: i, j: j, dI: dI, rayI: rayI,
                            rotIJ: rotIJ, transIJ: transIJ,
                            fxJ: Double(fj.fx), fyJ: Double(fj.fy), cxJ: Double(fj.cx), cyJ: Double(fj.cy),
                            weight: 0.35
                        ))
                    }
                }

                // Co-visibility overlap > 35% gate (prevents noisy grazing-angle constraints)
                if tested > 0 && (Double(covisible) / Double(tested)) >= 0.35 {
                    crossSamples.append(contentsOf: pairCandidates)
                }
            }
        }

        // 4. Stage 1B: True Nonlinear Levenberg-Marquardt over 2K <= 128 variables
        let initObj = evaluateObjective(params: params, frames: sampledFrames, framePairs: framePairs, crossSamples: crossSamples)
        var currentObj = initObj
        var mu = 1e-2
        var lmIters = 0
        var solveRetries = 0

        for iter in 0..<8 {
            guard let step = computeLMNormalEquationStep(
                params: params,
                frames: sampledFrames,
                framePairs: framePairs,
                crossSamples: crossSamples,
                dampingMu: mu
            ) else {
                // On Cholesky (sposv_) failure, escalate diagonal damping and retry instead of aborting immediately
                solveRetries += 1
                mu = min(1e6, mu * 10.0)
                if solveRetries >= 3 { break }
                continue
            }
            solveRetries = 0

            var candidate = params
            var maxDelta = 0.0
            for k in 0..<count {
                let da = step[k * 2]
                let db = step[k * 2 + 1]
                candidate[k].alpha = max(1e-4, params[k].alpha + da)
                candidate[k].beta = min(max(params[k].beta + db, -0.35), 0.50)
                maxDelta = max(maxDelta, max(abs(da), abs(db)))
            }
            let candObj = evaluateObjective(params: candidate, frames: sampledFrames, framePairs: framePairs, crossSamples: crossSamples)
            if candObj < currentObj {
                params = candidate
                currentObj = candObj
                mu = max(1e-5, mu * 0.35)
                lmIters = iter + 1
                if maxDelta < 1e-4 { break }
            } else {
                mu = min(1e4, mu * 5.0)
            }
        }

        // 5. Optional AprilTag global metric scale lock (Tier A override)
        // Convention: `estimatedScaleFactor = trueTagSize / observedTagSize` (metric correction multiplier).
        // Because `z_true = z_est * factor`, inverse depth satisfies `1 / z_true = (alpha * d + beta) / factor`.
        var aprilTagFactor = 1.0
        if !priors.aprilTagObservations.isEmpty {
            let validFactors = priors.aprilTagObservations.map(\.estimatedScaleFactor).filter { $0 > 0.25 && $0 < 4.0 }.sorted()
            if !validFactors.isEmpty {
                aprilTagFactor = validFactors[validFactors.count / 2]
                for k in 0..<count {
                    params[k].alpha /= aprilTagFactor
                    params[k].beta /= aprilTagFactor
                }
            }
        }

        // 6. Compute verification RMS & 4-tier degradation confidence + Phase 0 diagnostic CSV
        var sqErrSum = 0.0
        var errCount = 0
        var csv = "frameIdx,alpha,beta,anchorCount,medianErrorMeters\n"
        for k in 0..<count {
            let (a, b) = params[k]
            var errs: [Double] = []
            for p in framePairs[k] {
                let predInvZ = a * p.rel + b
                guard predInvZ > 0.10 else { continue }
                let e = abs((1.0 / predInvZ) - (1.0 / p.invZ))
                errs.append(e)
                sqErrSum += e * e
                errCount += 1
            }
            errs.sort()
            let med = errs.isEmpty ? -1.0 : errs[errs.count / 2]
            csv += String(format: "%d,%.6f,%.6f,%d,%.5f\n", sampledFrames[k].frameIndex, a, b, framePairs[k].count, med)
        }
        let rms = errCount > 0 ? sqrt(sqErrSum / Double(errCount)) : 0.25

        let tier: ScaleConfidenceTier
        if priors.hasLiDARDepth || !priors.aprilTagObservations.isEmpty {
            tier = .tierA
        } else if seenAnchorIDs.count >= 25 && totalGoodAnchors >= count * 6 && rms <= 0.08 {
            tier = .tierB
        } else if !priors.horizontalPlaneHeights.isEmpty || seenAnchorIDs.count >= 8 {
            tier = .tierC
        } else {
            tier = .tierD
        }

        // Expand solved params back to full `frames.count` via nearest/linear interpolation if subsampled
        let fullParams: [(alpha: Double, beta: Double)]
        if totalCount == count {
            fullParams = params
        } else {
            var expanded = [(alpha: Double, beta: Double)](repeating: params[0], count: totalCount)
            var sPtr = 0
            for idx in 0..<totalCount {
                while sPtr + 1 < sampledIndices.count && sampledIndices[sPtr + 1] <= idx {
                    sPtr += 1
                }
                if sPtr + 1 < sampledIndices.count && sampledIndices[sPtr] < idx {
                    let i0 = sampledIndices[sPtr], i1 = sampledIndices[sPtr + 1]
                    let t = Double(idx - i0) / Double(max(1, i1 - i0))
                    expanded[idx] = (
                        alpha: params[sPtr].alpha * (1.0 - t) + params[sPtr + 1].alpha * t,
                        beta: params[sPtr].beta * (1.0 - t) + params[sPtr + 1].beta * t
                    )
                } else {
                    expanded[idx] = params[sPtr]
                }
            }
            fullParams = expanded
        }

        return ScaleLockSolution(
            params: fullParams,
            confidenceTier: tier,
            verificationRMSMeters: rms,
            initialObjective: initObj,
            finalObjective: currentObj,
            lmIterations: lmIters,
            diagnosticCSV: csv
        )
    }

    /// Evaluates nonlinear Huber objective over anchor pairs + cross-frame reprojection consistency.
    public static func evaluateObjective(
        params: [(alpha: Double, beta: Double)],
        frames: [ScaleLockFrameInput],
        framePairs: [[(rel: Double, invZ: Double, weight: Double)]],
        crossSamples: [CrossFrameSample],
        lambdaBeta: Double = 0.02,
        huberDelta: Double = 0.08
    ) -> Double {
        var total = 0.0
        for k in params.indices {
            let (a, b) = params[k]
            total += 0.5 * lambdaBeta * b * b
            for p in framePairs[k] {
                let r = a * p.rel + b - p.invZ
                total += p.weight * huberLoss(r, delta: huberDelta)
            }
        }
        for s in crossSamples {
            guard let (r, _, _, _, _) = evaluateCrossResidualAndJacobian(sample: s, params: params, frames: frames) else { continue }
            total += s.weight * huberLoss(r, delta: huberDelta)
        }
        return total
    }

    /// Analytical residual & partial derivatives `(dr/dAlphaI, dr/dBetaI, dr/dAlphaJ, dr/dBetaJ)`
    /// for cross-frame rational inverse-depth consistency `r = 1/Z_{i->j}(alpha_i, beta_i) - (alpha_j * d_j + beta_j)`.
    public static func evaluateCrossResidualAndJacobian(
        sample s: CrossFrameSample,
        params: [(alpha: Double, beta: Double)],
        frames: [ScaleLockFrameInput]
    ) -> (residual: Double, drDaI: Double, drDbI: Double, drDaJ: Double, drDbJ: Double)? {
        let (ai, bi) = params[s.i]
        let (aj, bj) = params[s.j]
        let invZi = ai * s.dI + bi
        guard invZi > 0.12 && invZi < 4.5 else { return nil }
        let zi = 1.0 / invZi

        let pCamI = s.rayI * zi
        let pCamJ = s.rotIJ * pCamI + s.transIJ
        let zJ = -pCamJ.z
        guard zJ > 0.22 && zJ < 8.0 else { return nil }

        let uJ = pCamJ.x * s.fxJ / zJ + s.cxJ
        let vJ = -pCamJ.y * s.fyJ / zJ + s.cyJ
        let dispJ = frames[s.j].disparity
        guard uJ >= 1.5 && uJ < Double(dispJ.width - 2) && vJ >= 1.5 && vJ < Double(dispJ.height - 2) else { return nil }

        let dJ = Double(sampleBilinear(dispJ, u: Float(uJ), v: Float(vJ)))
        guard dJ.isFinite && dJ > 1e-4 else { return nil }

        let predInvZJ = 1.0 / zJ
        let r = predInvZJ - (aj * dJ + bj)

        // Exact analytical chain rule including both 1/zJ and reprojected pixel gradient d(D_j(u_j, v_j))/d(invZi):
        // pCamJ = rRay * (1/invZi) + transIJ -> dpJ/d(invZi) = -rRay / invZi^2
        let rRay = s.rotIJ * s.rayI
        let invZiSq = max(invZi * invZi, 1e-9)
        let zJSq = max(zJ * zJ, 1e-9)
        let dpJ = -rRay / invZiSq
        let dzJ = -dpJ.z
        let dInvZJdInvZi = -dzJ / zJSq

        let duJdInvZi = s.fxJ * (zJ * dpJ.x - pCamJ.x * dzJ) / zJSq
        let dvJdInvZi = -s.fyJ * (zJ * dpJ.y - pCamJ.y * dzJ) / zJSq
        let dDdu = Double(sampleBilinear(dispJ, u: Float(uJ + 0.5), v: Float(vJ)) - sampleBilinear(dispJ, u: Float(uJ - 0.5), v: Float(vJ)))
        let dDdv = Double(sampleBilinear(dispJ, u: Float(uJ), v: Float(vJ + 0.5)) - sampleBilinear(dispJ, u: Float(uJ), v: Float(vJ - 0.5)))

        let drDInvZi = dInvZJdInvZi - aj * (dDdu * duJdInvZi + dDdv * dvJdInvZi)
        let drDaI = drDInvZi * s.dI
        let drDbI = drDInvZi
        let drDaJ = -dJ
        let drDbJ = -1.0
        return (r, drDaI, drDbI, drDaJ, drDbJ)
    }

    private static func computeLMNormalEquationStep(
        params: [(alpha: Double, beta: Double)],
        frames: [ScaleLockFrameInput],
        framePairs: [[(rel: Double, invZ: Double, weight: Double)]],
        crossSamples: [CrossFrameSample],
        dampingMu: Double,
        lambdaBeta: Double = 0.02,
        huberDelta: Double = 0.08
    ) -> [Double]? {
        let n = params.count * 2
        // Column-major symmetric matrix H = J^T W J (n x n) and rhs g = -J^T W r (n)
        var hMat = [Float](repeating: 0, count: n * n)
        var rhs = [Float](repeating: 0, count: n)

        func addNormal2(_ idx0: Int, _ idx1: Int, _ j0: Double, _ j1: Double, _ r: Double, _ w: Double) {
            let wj0 = Float(w * j0), wj1 = Float(w * j1)
            hMat[idx0 * n + idx0] += wj0 * Float(j0)
            hMat[idx0 * n + idx1] += wj0 * Float(j1)
            hMat[idx1 * n + idx0] += wj1 * Float(j0)
            hMat[idx1 * n + idx1] += wj1 * Float(j1)
            rhs[idx0] -= wj0 * Float(r)
            rhs[idx1] -= wj1 * Float(r)
        }

        for k in params.indices {
            let (a, b) = params[k]
            let ia = k * 2, ib = k * 2 + 1
            // Ridge prior on beta
            hMat[ib * n + ib] += Float(lambdaBeta)
            rhs[ib] -= Float(lambdaBeta * b)
            for p in framePairs[k] {
                let r = a * p.rel + b - p.invZ
                let hw = p.weight * huberWeight(r, delta: huberDelta)
                addNormal2(ia, ib, p.rel, 1.0, r, hw)
            }
        }

        for s in crossSamples {
            guard let (r, daI, dbI, daJ, dbJ) = evaluateCrossResidualAndJacobian(sample: s, params: params, frames: frames) else { continue }
            let hw = s.weight * huberWeight(r, delta: huberDelta)
            let idxs = [s.i * 2, s.i * 2 + 1, s.j * 2, s.j * 2 + 1]
            let jac = [daI, dbI, daJ, dbJ]
            for a in 0..<4 {
                let ia = idxs[a]
                let wja = Float(hw * jac[a])
                rhs[ia] -= wja * Float(r)
                for b in 0..<4 {
                    hMat[idxs[b] * n + ia] += wja * Float(jac[b])
                }
            }
        }

        // Apply Levenberg-Marquardt diagonal damping
        for i in 0..<n {
            let diag = max(Double(hMat[i * n + i]), 1e-4)
            hMat[i * n + i] += Float(dampingMu * diag + 1e-5)
        }

        var uplo: CChar = Int8(UInt8(ascii: "U"))
        var nn = __LAPACK_int(n)
        var nrhs = __LAPACK_int(1)
        var lda = __LAPACK_int(n)
        var ldb = __LAPACK_int(n)
        var info: __LAPACK_int = 0
        sposv_(&uplo, &nn, &nrhs, &hMat, &lda, &rhs, &ldb, &info)
        guard info == 0 else { return nil }
        let out = rhs.map { Double($0) }
        return out.allSatisfy(\.isFinite) ? out : nil
    }

    private static func huberLoss(_ r: Double, delta: Double) -> Double {
        let a = abs(r)
        return a <= delta ? (0.5 * a * a) : (delta * (a - 0.5 * delta))
    }

    private static func huberWeight(_ r: Double, delta: Double) -> Double {
        let a = abs(r)
        return a <= delta ? 1.0 : (delta / max(a, 1e-9))
    }

    public static func sampleBilinear(_ map: DisparityMap, u: Float, v: Float) -> Float {
        let x0 = max(0, min(map.width - 2, Int(floor(u))))
        let y0 = max(0, min(map.height - 2, Int(floor(v))))
        let fx = max(0, min(1, u - Float(x0)))
        let fy = max(0, min(1, v - Float(y0)))
        let v00 = map.values[y0 * map.width + x0]
        let v10 = map.values[y0 * map.width + x0 + 1]
        let v01 = map.values[(y0 + 1) * map.width + x0]
        let v11 = map.values[(y0 + 1) * map.width + x0 + 1]
        let top = v00 * (1 - fx) + v10 * fx
        let bot = v01 * (1 - fx) + v11 * fx
        return top * (1 - fy) + bot * fy
    }
}

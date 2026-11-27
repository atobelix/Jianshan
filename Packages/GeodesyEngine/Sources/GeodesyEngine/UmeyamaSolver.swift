import Foundation
import JianshanDomain
#if canImport(Accelerate)
import Accelerate
#endif

/// Umeyama (1991) closed-form 7-parameter 3D similarity transformation solver:
/// Minimizes sum || q_i - (s * R * p_i + t) ||^2 with R in SO(3) (det(R) = +1).
/// Uses Accelerate LAPACK `dgesvd_` on Apple platforms and a pure-Swift 3x3 Jacobi SVD fallback elsewhere.
public struct UmeyamaSolver: Sendable {
    public init() {}

    public func solve(
        sourcePoints: [(id: UUID, point: [Double])],
        targetPoints: [[Double]]
    ) throws -> Transform7P {
        let n = sourcePoints.count
        guard n >= 3, targetPoints.count == n else {
            throw GeodesyError.insufficientControlPoints(minimum: 3)
        }

        // 1. Centroids mu_P and mu_Q
        var muP = [0.0, 0.0, 0.0]
        var muQ = [0.0, 0.0, 0.0]
        for i in 0..<n {
            for k in 0..<3 {
                muP[k] += sourcePoints[i].point[k]
                muQ[k] += targetPoints[i][k]
            }
        }
        let invN = 1.0 / Double(n)
        for k in 0..<3 {
            muP[k] *= invN
            muQ[k] *= invN
        }

        // 2. Source variance sigma_P^2 and 3x3 cross-covariance matrix Sigma
        var sigmaP2 = 0.0
        var cov = Array(repeating: Array(repeating: 0.0, count: 3), count: 3)
        for i in 0..<n {
            let dp = [
                sourcePoints[i].point[0] - muP[0],
                sourcePoints[i].point[1] - muP[1],
                sourcePoints[i].point[2] - muP[2]
            ]
            let dq = [
                targetPoints[i][0] - muQ[0],
                targetPoints[i][1] - muQ[1],
                targetPoints[i][2] - muQ[2]
            ]
            sigmaP2 += dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]
            for r in 0..<3 {
                for c in 0..<3 {
                    cov[r][c] += dq[r] * dp[c]
                }
            }
        }
        sigmaP2 *= invN
        guard sigmaP2 > 1e-12 else {
            throw GeodesyError.degenerateGeometry
        }
        for r in 0..<3 {
            for c in 0..<3 {
                cov[r][c] *= invN
            }
        }

        // 3. SVD: cov = U * diag(D) * V^T
        let (u, d, vt) = try computeSVD3x3(cov)

        // 4. Reflection handling: ensure R = U * S * V^T has det(R) = +1
        var sDiag = [1.0, 1.0, 1.0]
        if determinant3x3(u) * determinant3x3(vt) < 0.0 {
            sDiag[2] = -1.0
        }

        var uScaled = u
        for r in 0..<3 {
            for c in 0..<3 {
                uScaled[r][c] *= sDiag[c]
            }
        }
        let rotation = multiply3x3(uScaled, vt)

        // 5. Scale s = (1 / sigma_P^2) * trace(diag(D) * diag(sDiag))
        let traceDS = d[0] * sDiag[0] + d[1] * sDiag[1] + d[2] * sDiag[2]
        let scale = traceDS / sigmaP2
        guard scale.isFinite, scale > 0 else {
            throw GeodesyError.degenerateGeometry
        }

        // 6. Translation t = mu_Q - s * R * mu_P
        let rMuP = multiplyMatVec(rotation, muP)
        let translation = [
            muQ[0] - scale * rMuP[0],
            muQ[1] - scale * rMuP[1],
            muQ[2] - scale * rMuP[2]
        ]

        // 7. Per-point residuals & overall RMSE
        var residuals: [UUID: Double] = [:]
        var sumSqErr = 0.0
        for i in 0..<n {
            let p = sourcePoints[i].point
            let q = targetPoints[i]
            let rp = multiplyMatVec(rotation, p)
            let ex = q[0] - (scale * rp[0] + translation[0])
            let ey = q[1] - (scale * rp[1] + translation[1])
            let ez = q[2] - (scale * rp[2] + translation[2])
            let sq = ex * ex + ey * ey + ez * ez
            residuals[sourcePoints[i].id] = sqrt(sq)
            sumSqErr += sq
        }
        let rmse = sqrt(sumSqErr * invN)

        return Transform7P(
            scale: scale,
            rotation: rotation,
            translation: translation,
            rmseMeters: rmse,
            perPointResiduals: residuals
        )
    }

    /// Computes a relative scale factor from two points with a known physical baseline distance (e.g. a 1m scale bar).
    public func solveKnownBaselineScale(
        pointA: [Double],
        pointB: [Double],
        knownDistanceMeters: Double
    ) throws -> Double {
        guard pointA.count == 3, pointB.count == 3, knownDistanceMeters > 1e-4 else {
            throw GeodesyError.invalidCoordinate
        }
        let dx = pointB[0] - pointA[0]
        let dy = pointB[1] - pointA[1]
        let dz = pointB[2] - pointA[2]
        let localDist = sqrt(dx * dx + dy * dy + dz * dz)
        guard localDist > 1e-6 else {
            throw GeodesyError.degenerateGeometry
        }
        return knownDistanceMeters / localDist
    }

    private func computeSVD3x3(_ matrix: [[Double]]) throws -> ([[Double]], [Double], [[Double]]) {
        #if canImport(Accelerate)
        var a = [Double](repeating: 0.0, count: 9)
        for r in 0..<3 {
            for c in 0..<3 {
                a[c * 3 + r] = matrix[r][c]
            }
        }
        var jobu: Int8 = 65 // 'A'
        var jobvt: Int8 = 65 // 'A'
        var m: __CLPK_integer = 3
        var n: __CLPK_integer = 3
        var lda: __CLPK_integer = 3
        var s = [Double](repeating: 0.0, count: 3)
        var uCol = [Double](repeating: 0.0, count: 9)
        var ldu: __CLPK_integer = 3
        var vtCol = [Double](repeating: 0.0, count: 9)
        var ldvt: __CLPK_integer = 3
        var lwork: __CLPK_integer = 64
        var work = [Double](repeating: 0.0, count: Int(lwork))
        var info: __CLPK_integer = 0

        dgesvd_(&jobu, &jobvt, &m, &n, &a, &lda, &s, &uCol, &ldu, &vtCol, &ldvt, &work, &lwork, &info)
        guard info == 0 else {
            throw GeodesyError.svdFailure(Int32(info))
        }

        var u = Array(repeating: Array(repeating: 0.0, count: 3), count: 3)
        var vt = Array(repeating: Array(repeating: 0.0, count: 3), count: 3)
        for r in 0..<3 {
            for c in 0..<3 {
                u[r][c] = uCol[c * 3 + r]
                vt[r][c] = vtCol[c * 3 + r]
            }
        }
        return (u, s, vt)
        #else
        return computeJacobiSVD3x3(matrix)
        #endif
    }

    /// Pure-Swift 3x3 One-Sided Jacobi SVD (A = U * diag(S) * V^T) for cross-platform determinism.
    public func computeJacobiSVD3x3(_ matrix: [[Double]]) -> ([[Double]], [Double], [[Double]]) {
        var b = matrix
        var v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        let pairs = [(0, 1), (0, 2), (1, 2)]

        for _ in 0..<30 {
            var converged = true
            for (p, q) in pairs {
                var app = 0.0, aqq = 0.0, apq = 0.0
                for r in 0..<3 {
                    app += b[r][p] * b[r][p]
                    aqq += b[r][q] * b[r][q]
                    apq += b[r][p] * b[r][q]
                }
                if abs(apq) > 1e-14 * sqrt(app * aqq) {
                    converged = false
                    let tau = (aqq - app) / (2.0 * apq)
                    let t = (tau >= 0 ? 1.0 : -1.0) / (abs(tau) + sqrt(1.0 + tau * tau))
                    let c = 1.0 / sqrt(1.0 + t * t)
                    let s = t * c
                    for r in 0..<3 {
                        let bp = b[r][p], bq = b[r][q]
                        b[r][p] = c * bp - s * bq
                        b[r][q] = s * bp + c * bq
                        let vp = v[r][p], vq = v[r][q]
                        v[r][p] = c * vp - s * vq
                        v[r][q] = s * vp + c * vq
                    }
                }
            }
            if converged { break }
        }

        var singularValues = [0.0, 0.0, 0.0]
        var u = Array(repeating: Array(repeating: 0.0, count: 3), count: 3)
        for col in 0..<3 {
            let norm = sqrt(b[0][col] * b[0][col] + b[1][col] * b[1][col] + b[2][col] * b[2][col])
            singularValues[col] = norm
            if norm > 1e-14 {
                for r in 0..<3 { u[r][col] = b[r][col] / norm }
            }
        }

        // Sort singular values descending
        let order = [0, 1, 2].sorted { singularValues[$0] > singularValues[$1] }
        let sortedS = order.map { singularValues[$0] }
        var sortedU = Array(repeating: Array(repeating: 0.0, count: 3), count: 3)
        var sortedVt = Array(repeating: Array(repeating: 0.0, count: 3), count: 3)
        for (newCol, oldCol) in order.enumerated() {
            for r in 0..<3 {
                sortedU[r][newCol] = u[r][oldCol]
                sortedVt[newCol][r] = v[r][oldCol]
            }
        }
        return (sortedU, sortedS, sortedVt)
    }

    private func determinant3x3(_ m: [[Double]]) -> Double {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    private func multiply3x3(_ a: [[Double]], _ b: [[Double]]) -> [[Double]] {
        var res = Array(repeating: Array(repeating: 0.0, count: 3), count: 3)
        for i in 0..<3 {
            for j in 0..<3 {
                res[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]
            }
        }
        return res
    }

    private func multiplyMatVec(_ m: [[Double]], _ v: [Double]) -> [Double] {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]
        ]
    }
}

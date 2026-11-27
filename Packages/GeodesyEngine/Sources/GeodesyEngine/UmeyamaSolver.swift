import Foundation
import JianshanDomain
#if canImport(Accelerate)
import Accelerate
#endif

/// Umeyama (1991) closed-form 7-parameter 3D similarity transformation solver:
/// Minimizes sum || q_i - (s * R * p_i + t) ||^2 with R in SO(3) (det(R) = +1).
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

        // 1. Compute centroids mu_P and mu_Q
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

        // 2. Compute source variance sigma_P^2 and 3x3 cross-covariance matrix Sigma = (1/n) sum (q_i - mu_Q)(p_i - mu_P)^T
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

        // 3. SVD of 3x3 covariance matrix: cov = U * diag(D) * V^T
        let (u, d, vt) = try computeSVD3x3(cov)

        // 4. Reflection handling: ensure R = U * S * V^T has det(R) = +1
        let detU = determinant3x3(u)
        let detVt = determinant3x3(vt)
        var sDiag = [1.0, 1.0, 1.0]
        if detU * detVt < 0.0 {
            sDiag[2] = -1.0
        }

        // R = U * diag(sDiag) * V^T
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
        let rMuP = [
            rotation[0][0] * muP[0] + rotation[0][1] * muP[1] + rotation[0][2] * muP[2],
            rotation[1][0] * muP[0] + rotation[1][1] * muP[1] + rotation[1][2] * muP[2],
            rotation[2][0] * muP[0] + rotation[2][1] * muP[1] + rotation[2][2] * muP[2]
        ]
        let translation = [
            muQ[0] - scale * rMuP[0],
            muQ[1] - scale * rMuP[1],
            muQ[2] - scale * rMuP[2]
        ]

        // 7. Compute per-point residuals & overall RMSE
        var residuals: [UUID: Double] = [:]
        var sumSqErr = 0.0
        for i in 0..<n {
            let p = sourcePoints[i].point
            let q = targetPoints[i]
            let rx = rotation[0][0] * p[0] + rotation[0][1] * p[1] + rotation[0][2] * p[2]
            let ry = rotation[1][0] * p[0] + rotation[1][1] * p[1] + rotation[1][2] * p[2]
            let rz = rotation[2][0] * p[0] + rotation[2][1] * p[1] + rotation[2][2] * p[2]
            let ex = q[0] - (scale * rx + translation[0])
            let ey = q[1] - (scale * ry + translation[1])
            let ez = q[2] - (scale * rz + translation[2])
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

    private func computeSVD3x3(_ matrix: [[Double]]) throws -> ([[Double]], [Double], [[Double]]) {
        #if canImport(Accelerate)
        // LAPACK uses column-major storage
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
        throw GeodesyError.svdFailure(-1)
        #endif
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
}

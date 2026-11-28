import Foundation
import simd

/// Decoupled online scale tracker for live capture (RFC v2.0 §5.2.5, Review Item B).
/// Instead of EMA-smoothing coupled `(alpha, beta)` directly (which mixes scale and shift across
/// differently normalized neural frames), this tracker smooths the mapped metric inverse-depth
/// quantiles `(invZ_p10, invZ_p90)` and recovers `(alpha, beta)` per frame from the frame's own
/// `(d_p10, d_p90)` quantiles.
public actor OnlineScaleTracker {
    private var smoothedInvZP10: Double?
    private var smoothedInvZP90: Double?
    private let emaAlpha: Double

    public init(emaAlpha: Double = 0.35) {
        self.emaAlpha = max(0.05, min(0.95, emaAlpha))
    }

    public func reset() {
        smoothedInvZP10 = nil
        smoothedInvZP90 = nil
    }

    /// Solves regularized `(alpha, beta)` for a live disparity frame and applies decoupled quantile smoothing.
    /// Returns `(alpha, beta)` with `beta` in m^-1, or `nil` if anchors are insufficient.
    public func update(
        disparityPairs: [(rel: Double, invZ: Double, weight: Double)]
    ) -> (alpha: Double, beta: Double)? {
        guard disparityPairs.count >= 6 else { return nil }
        guard let raw = MetricScaleLockSolver.solveSingleFrameRegularizedHuber(pairs: disparityPairs) else {
            return nil
        }

        let sortedRel = disparityPairs.map(\.rel).sorted()
        let d10 = sortedRel[Int(Double(sortedRel.count - 1) * 0.10)]
        let d90 = sortedRel[Int(Double(sortedRel.count - 1) * 0.90)]
        guard (d90 - d10) > 1e-4 else { return raw }

        let y10 = max(0.10, min(4.5, raw.alpha * d10 + raw.beta))
        let y90 = max(y10 + 0.02, min(5.0, raw.alpha * d90 + raw.beta))

        let targetY10: Double
        let targetY90: Double
        if let prev10 = smoothedInvZP10, let prev90 = smoothedInvZP90 {
            targetY10 = (1.0 - emaAlpha) * prev10 + emaAlpha * y10
            targetY90 = (1.0 - emaAlpha) * prev90 + emaAlpha * y90
        } else {
            targetY10 = y10
            targetY90 = y90
        }
        smoothedInvZP10 = targetY10
        smoothedInvZP90 = targetY90

        let alpha = (targetY90 - targetY10) / (d90 - d10)
        let beta = targetY10 - alpha * d10
        guard alpha.isFinite, beta.isFinite, alpha > 1e-5, beta >= -0.45, beta <= 0.60 else {
            return raw
        }
        return (alpha, beta)
    }
}

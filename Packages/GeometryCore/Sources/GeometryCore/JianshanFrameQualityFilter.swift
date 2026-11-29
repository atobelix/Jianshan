import Foundation
import simd
import JianshanDomain

/// Per-frame quality diagnostics computed during Stage 1 offline filtering (RFC v3.0 §6.1).
public struct FrameQualityAssessment: Codable, Sendable, Equatable {
    public let frameIndex: Int
    public let estimatedMotionBlurPx: Float
    public let sharpnessScore: Double
    public let meanLuma: Float?
    public let clippedLumaFraction: Float?
    public let kept: Bool
    public let dropReason: String?

    public init(
        frameIndex: Int,
        estimatedMotionBlurPx: Float,
        sharpnessScore: Double,
        meanLuma: Float? = nil,
        clippedLumaFraction: Float? = nil,
        kept: Bool,
        dropReason: String? = nil
    ) {
        self.frameIndex = frameIndex
        self.estimatedMotionBlurPx = estimatedMotionBlurPx
        self.sharpnessScore = sharpnessScore
        self.meanLuma = meanLuma
        self.clippedLumaFraction = clippedLumaFraction
        self.kept = kept
        self.dropReason = dropReason
    }
}

/// Filters captured keyframes using physical camera motion blur (pixels over exposure)
/// rather than naive Laplacian variance alone, protecting sharp low-texture surfaces
/// such as desks and plain walls while enforcing a minimum retention floor.
public enum JianshanFrameQualityFilter {

    /// Estimates worst-case motion blur in pixels from angular velocity, exposure duration, and focal length.
    public static func estimateMotionBlurPixels(
        angularVelocityRadPerSec: Double,
        exposureDurationSec: Double?,
        focalLengthPx: Float,
        translationalSpeedMetersPerSec: Double = 0,
        medianDepthMeters: Double = 1.0
    ) -> Float {
        let dt = max(0.0, exposureDurationSec ?? (1.0 / 60.0))
        let rotBlur = Double(focalLengthPx) * abs(angularVelocityRadPerSec) * dt
        let safeDepth = max(0.25, medianDepthMeters)
        let transBlur = Double(focalLengthPx) * (abs(translationalSpeedMetersPerSec) / safeDepth) * dt
        return Float(rotBlur + transBlur)
    }

    /// Evaluates a list of `KeyframeMeta` records and returns kept indices plus per-frame assessments.
    public static func filter(
        frames: [KeyframeMeta],
        parameters: FrameQualityParameters = FrameQualityParameters(),
        lumaStatsByIndex: [Int: (mean: Float, clippedFraction: Float)] = [:]
    ) -> (keptIndices: [Int], assessments: [FrameQualityAssessment]) {
        guard parameters.enabled, frames.count > parameters.minKeptFrames else {
            let assessments = frames.enumerated().map { idx, meta in
                FrameQualityAssessment(
                    frameIndex: idx,
                    estimatedMotionBlurPx: 0,
                    sharpnessScore: meta.sharpnessScore,
                    kept: true
                )
            }
            return (Array(frames.indices), assessments)
        }

        // Compute per-frame translational velocity from adjacent camera centers when timestamps are valid.
        var blurByIdx = [Float](repeating: 0, count: frames.count)
        for i in frames.indices {
            let meta = frames[i]
            let fx = meta.intrinsics.count >= 1 && meta.intrinsics[0] > 10 ? meta.intrinsics[0] : 1000.0
            var linSpeed = 0.0
            if i > 0, meta.cameraTransform.count == 16, frames[i - 1].cameraTransform.count == 16 {
                let dt = meta.timestamp.timeIntervalSince(frames[i - 1].timestamp)
                if dt > 1e-3 && dt < 2.0 {
                    let p0 = SIMD3<Float>(frames[i - 1].cameraTransform[12], frames[i - 1].cameraTransform[13], frames[i - 1].cameraTransform[14])
                    let p1 = SIMD3<Float>(meta.cameraTransform[12], meta.cameraTransform[13], meta.cameraTransform[14])
                    linSpeed = Double(simd_distance(p0, p1)) / dt
                }
            }
            blurByIdx[i] = estimateMotionBlurPixels(
                angularVelocityRadPerSec: meta.angularVelocityRadPerSec,
                exposureDurationSec: meta.exposureDuration,
                focalLengthPx: fx,
                translationalSpeedMetersPerSec: linSpeed,
                medianDepthMeters: Double(parameters.motionBlurFallbackDepth)
            )
        }

        var keptMask = [Bool](repeating: true, count: frames.count)
        var reasons = [String?](repeating: nil, count: frames.count)

        for i in frames.indices {
            let blur = blurByIdx[i]
            if parameters.maxMotionBlurPixels > 0 && blur > parameters.maxMotionBlurPixels {
                keptMask[i] = false
                reasons[i] = String(format: "motion_blur_%.2fpx", blur)
                continue
            }
            if let stats = lumaStatsByIndex[i] {
                if stats.mean < parameters.darkMeanThreshold {
                    keptMask[i] = false
                    reasons[i] = "underexposed"
                } else if stats.mean > parameters.brightMeanThreshold {
                    keptMask[i] = false
                    reasons[i] = "overexposed"
                } else if stats.clippedFraction > parameters.maxClippedLumaFraction {
                    keptMask[i] = false
                    reasons[i] = "clipped_luma"
                }
            }
        }

        // Safety-net floor: guarantee at least max(minKeptFrames, ceil(minKeepFraction * count)) frames survive.
        let requiredCount = min(
            frames.count,
            max(parameters.minKeptFrames, Int(ceil(Float(frames.count) * parameters.minKeepFraction)))
        )
        var currentKept = keptMask.reduce(0) { $0 + ($1 ? 1 : 0) }
        if currentKept < requiredCount {
            let droppedSorted = frames.indices
                .filter { !keptMask[$0] }
                .sorted { blurByIdx[$0] < blurByIdx[$1] }
            for idx in droppedSorted where currentKept < requiredCount {
                keptMask[idx] = true
                reasons[idx] = nil
                currentKept += 1
            }
        }

        var keptIndices: [Int] = []
        var assessments: [FrameQualityAssessment] = []
        keptIndices.reserveCapacity(currentKept)
        assessments.reserveCapacity(frames.count)

        for i in frames.indices {
            if keptMask[i] { keptIndices.append(i) }
            let stats = lumaStatsByIndex[i]
            assessments.append(FrameQualityAssessment(
                frameIndex: i,
                estimatedMotionBlurPx: blurByIdx[i],
                sharpnessScore: frames[i].sharpnessScore,
                meanLuma: stats?.mean,
                clippedLumaFraction: stats?.clippedFraction,
                kept: keptMask[i],
                dropReason: reasons[i]
            ))
        }
        return (keptIndices, assessments)
    }
}

import Foundation
import simd
import CoreVideo
import Accelerate
import JianshanDomain

public struct KeyframeFilterConfiguration: Sendable {
    public var minTranslationMeters: Float
    public var minRotationDegrees: Float
    public var dwellRefinementSeconds: TimeInterval
    public var minLaplacianVariance: Double
    public var maxAngularVelocityRadPerSec: Double
    public var voxelLeafSizeMeters: Float

    public init(
        minTranslationMeters: Float = 0.18,
        minRotationDegrees: Float = 10.0,
        dwellRefinementSeconds: TimeInterval = 1.25,
        minLaplacianVariance: Double = 38.0,
        maxAngularVelocityRadPerSec: Double = 1.8,
        voxelLeafSizeMeters: Float = 0.06
    ) {
        self.minTranslationMeters = minTranslationMeters
        self.minRotationDegrees = minRotationDegrees
        self.dwellRefinementSeconds = dwellRefinementSeconds
        self.minLaplacianVariance = minLaplacianVariance
        self.maxAngularVelocityRadPerSec = maxAngularVelocityRadPerSec
        self.voxelLeafSizeMeters = voxelLeafSizeMeters
    }
}

public struct KeyframeEvaluation: Sendable {
    public let shouldCapture: Bool
    public let translationDelta: Float
    public let rotationDeltaDegrees: Float
    public let sharpnessScore: Double
    public let estimatedOverlap: Double
    public let warning: CaptureQualityWarning?
}

/// Evaluates candidate AR frames for baseline motion, sharpness (vImage Laplacian variance),
/// and voxel-grid downsampling for lightweight sparse previews.
public struct KeyframeFilter: Sendable {
    public let config: KeyframeFilterConfiguration

    public init(config: KeyframeFilterConfiguration = .init()) {
        self.config = config
    }

    public func evaluate(
        currentTransform: simd_float4x4,
        lastTransform: simd_float4x4?,
        secondsSinceLastCapture: TimeInterval = 0,
        sharpnessScore: Double,
        angularVelocityRadPerSec: Double,
        ambientIntensityLux: Double? = nil
    ) -> KeyframeEvaluation {
        if let lux = ambientIntensityLux, lux < 150.0 {
            return KeyframeEvaluation(
                shouldCapture: false,
                translationDelta: 0,
                rotationDeltaDegrees: 0,
                sharpnessScore: sharpnessScore,
                estimatedOverlap: 1.0,
                warning: .lowLight
            )
        }

        if angularVelocityRadPerSec > config.maxAngularVelocityRadPerSec {
            return KeyframeEvaluation(
                shouldCapture: false,
                translationDelta: 0,
                rotationDeltaDegrees: 0,
                sharpnessScore: sharpnessScore,
                estimatedOverlap: 1.0,
                warning: .movingTooFast
            )
        }

        if sharpnessScore < config.minLaplacianVariance {
            return KeyframeEvaluation(
                shouldCapture: false,
                translationDelta: 0,
                rotationDeltaDegrees: 0,
                sharpnessScore: sharpnessScore,
                estimatedOverlap: 1.0,
                warning: .motionBlur
            )
        }

        guard let last = lastTransform else {
            return KeyframeEvaluation(
                shouldCapture: true,
                translationDelta: 0,
                rotationDeltaDegrees: 0,
                sharpnessScore: sharpnessScore,
                estimatedOverlap: 1.0,
                warning: nil
            )
        }

        let pNow = SIMD3<Float>(currentTransform.columns.3.x, currentTransform.columns.3.y, currentTransform.columns.3.z)
        let pPrev = SIMD3<Float>(last.columns.3.x, last.columns.3.y, last.columns.3.z)
        let dist = simd_distance(pNow, pPrev)

        let qNow = simd_quatf(currentTransform)
        let qPrev = simd_quatf(last)
        let dotVal = min(1.0, abs(simd_dot(qNow.vector, qPrev.vector)))
        let angleRad = 2.0 * acos(dotVal)
        let angleDeg = angleRad * 180.0 / .pi

        let overlap = max(0.0, min(1.0, 1.0 - Double(dist) / 2.2 - Double(angleDeg) / 70.0))
        let warning: CaptureQualityWarning? = overlap < 0.50 ? .lowOverlap : nil
        // Trigger on baseline motion OR when user lingers over a complex object for extra detail
        let dwellTriggered = secondsSinceLastCapture >= config.dwellRefinementSeconds && (dist >= 0.03 || angleDeg >= 2.5)
        let triggered = dist >= config.minTranslationMeters || angleDeg >= config.minRotationDegrees || dwellTriggered

        return KeyframeEvaluation(
            shouldCapture: triggered,
            translationDelta: dist,
            rotationDeltaDegrees: angleDeg,
            sharpnessScore: sharpnessScore,
            estimatedOverlap: overlap,
            warning: warning
        )
    }

    /// Computes Laplacian variance on the luma (Y) plane of a CVPixelBuffer using Accelerate vImage.
    public static func computeLaplacianVariance(pixelBuffer: CVPixelBuffer) -> Double {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let width = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
        let height = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
        let bytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
        guard width > 16, height > 16, let baseAddress = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else {
            return 0.0
        }

        // Downsample 4x stride for fast <1ms real-time blur detection
        let stride = 4
        let sampleW = width / stride
        let sampleH = height / stride
        let ptr = baseAddress.assumingMemoryBound(to: UInt8.self)

        var gray = [Float](repeating: 0, count: sampleW * sampleH)
        for y in 0..<sampleH {
            let rowOffset = (y * stride) * bytesPerRow
            let outOffset = y * sampleW
            for x in 0..<sampleW {
                gray[outOffset + x] = Float(ptr[rowOffset + x * stride])
            }
        }

        var laplacian = [Float](repeating: 0, count: sampleW * sampleH)
        var kernel: [Float] = [
            0,  1, 0,
            1, -4, 1,
            0,  1, 0
        ]

        gray.withUnsafeMutableBufferPointer { srcBuf in
            laplacian.withUnsafeMutableBufferPointer { dstBuf in
                var src = vImage_Buffer(
                    data: srcBuf.baseAddress!,
                    height: vImagePixelCount(sampleH),
                    width: vImagePixelCount(sampleW),
                    rowBytes: sampleW * MemoryLayout<Float>.stride
                )
                var dst = vImage_Buffer(
                    data: dstBuf.baseAddress!,
                    height: vImagePixelCount(sampleH),
                    width: vImagePixelCount(sampleW),
                    rowBytes: sampleW * MemoryLayout<Float>.stride
                )
                vImageConvolve_PlanarF(&src, &dst, nil, 0, 0, &kernel, 3, 3, 0, vImage_Flags(kvImageEdgeExtend))
            }
        }

        var mean: Float = 0
        var stdDev: Float = 0
        vDSP_normalize(laplacian, 1, nil, 1, &mean, &stdDev, vDSP_Length(laplacian.count))
        return Double(stdDev * stdDev)
    }

    /// Voxel Grid Downsampling for lightweight real-time sparse point cloud preview.
    public func downsampleVoxelGrid(points: [SIMD3<Float>]) -> [SIMD3<Float>] {
        let leaf = max(config.voxelLeafSizeMeters, 0.01)
        struct VoxelKey: Hashable { let x: Int32; let y: Int32; let z: Int32 }
        var buckets: [VoxelKey: (sum: SIMD3<Float>, count: Int)] = [:]
        buckets.reserveCapacity(points.count / 2)

        for p in points {
            let key = VoxelKey(
                x: Int32(floor(p.x / leaf)),
                y: Int32(floor(p.y / leaf)),
                z: Int32(floor(p.z / leaf))
            )
            if var entry = buckets[key] {
                entry.sum += p
                entry.count += 1
                buckets[key] = entry
            } else {
                buckets[key] = (p, 1)
            }
        }
        return buckets.values.map { $0.sum / Float($0.count) }
    }
}

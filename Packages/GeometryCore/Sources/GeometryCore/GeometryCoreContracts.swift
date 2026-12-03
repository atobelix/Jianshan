import Foundation
import simd
import JianshanDomain

/// Parameters for physical motion-blur & exposure keyframe filtering (RFC v3.0 §6.1).
public struct FrameQualityParameters: Codable, Sendable, Equatable {
    public var enabled: Bool
    public var minKeptFrames: Int
    public var minKeepFraction: Float
    public var maxMotionBlurPixels: Float
    public var motionBlurFallbackDepth: Float
    public var maxBlurScore: Float
    public var blurScoreSharpCeiling: Float
    public var darkMeanThreshold: Float
    public var brightMeanThreshold: Float
    public var maxClippedLumaFraction: Float

    public init(
        enabled: Bool = true,
        minKeptFrames: Int = 12,
        minKeepFraction: Float = 0.65,
        maxMotionBlurPixels: Float = 3.0,
        motionBlurFallbackDepth: Float = 1.0,
        maxBlurScore: Float = 0.65,
        blurScoreSharpCeiling: Float = 0.60,
        darkMeanThreshold: Float = 0.04,
        brightMeanThreshold: Float = 0.96,
        maxClippedLumaFraction: Float = 0.35
    ) {
        self.enabled = enabled
        self.minKeptFrames = minKeptFrames
        self.minKeepFraction = minKeepFraction
        self.maxMotionBlurPixels = maxMotionBlurPixels
        self.motionBlurFallbackDepth = motionBlurFallbackDepth
        self.maxBlurScore = maxBlurScore
        self.blurScoreSharpCeiling = blurScoreSharpCeiling
        self.darkMeanThreshold = darkMeanThreshold
        self.brightMeanThreshold = brightMeanThreshold
        self.maxClippedLumaFraction = maxClippedLumaFraction
    }
}

/// Live preview rendering style for pure-vision Streaming MVS surfels (RFC v3.0 §5.1).
public enum LivePreviewDisplayMode: String, CaseIterable, Identifiable, Codable, Sendable {
    case texturedSurfels
    case coverageHeatmap
    case hidden

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .texturedSurfels: return "实时面元"
        case .coverageHeatmap: return "覆盖热图"
        case .hidden: return "纯相机"
        }
    }
}

/// Single multi-resolution surface element emitted by Streaming MVS during capture.
public struct CaptureSurfel: Sendable, Equatable {
    public let position: SIMD3<Float>
    public let normal: SIMD3<Float>
    public let color: SIMD3<Float>
    public let cellMeters: Float
    public let level: Int
    public let pointCount: Int
    public let viewCount: Int
    public let refinedShare: Float

    public init(
        position: SIMD3<Float>,
        normal: SIMD3<Float>,
        color: SIMD3<Float>,
        cellMeters: Float,
        level: Int,
        pointCount: Int,
        viewCount: Int,
        refinedShare: Float = 1.0
    ) {
        self.position = position
        self.normal = normal
        self.color = color
        self.cellMeters = cellMeters
        self.level = level
        self.pointCount = pointCount
        self.viewCount = viewCount
        self.refinedShare = refinedShare
    }

    public var splatOpacity: Float {
        (0.55 + 0.40 * min(1.0, Float(max(0, viewCount - 1)) / 3.0)) * refinedShare
    }
}

/// Immutable snapshot of live surfels and diagnostics for the Metal capture overlay.
public struct LiveSurfelSnapshot: Sendable, Equatable {
    public let surfels: [CaptureSurfel]
    public let processedKeyframes: Int
    public let droppedKeyframes: Int
    public let activeCellCount: Int
    public let avgLatencyMs: Double

    public init(
        surfels: [CaptureSurfel] = [],
        processedKeyframes: Int = 0,
        droppedKeyframes: Int = 0,
        activeCellCount: Int = 0,
        avgLatencyMs: Double = 0
    ) {
        self.surfels = surfels
        self.processedKeyframes = processedKeyframes
        self.droppedKeyframes = droppedKeyframes
        self.activeCellCount = activeCellCount
        self.avgLatencyMs = avgLatencyMs
    }
}

/// Output of offline Stage 1–3 geometric preprocessing (RFC v3.0 §6).
public struct RefinedGeometryBundle: Sendable {
    public let keptFrameIndices: [Int]
    public let refinedCameraToWorld: [simd_float4x4]
    public let sparseLandmarks: [SIMD3<Float>]
    public let baReprojectionRMSEPx: Float
    public let seedCloudURL: URL
    public let seedPointCount: Int
    public let mvsDepthViewCount: Int

    public init(
        keptFrameIndices: [Int],
        refinedCameraToWorld: [simd_float4x4],
        sparseLandmarks: [SIMD3<Float>],
        baReprojectionRMSEPx: Float,
        seedCloudURL: URL,
        seedPointCount: Int,
        mvsDepthViewCount: Int
    ) {
        self.keptFrameIndices = keptFrameIndices
        self.refinedCameraToWorld = refinedCameraToWorld
        self.sparseLandmarks = sparseLandmarks
        self.baReprojectionRMSEPx = baReprojectionRMSEPx
        self.seedCloudURL = seedCloudURL
        self.seedPointCount = seedPointCount
        self.mvsDepthViewCount = mvsDepthViewCount
    }
}

/// Offline geometry preprocessing contract: Frame Filter -> ORB+ARKit BA -> CostVolume MVS.
public protocol OfflineGeometryPreprocessor: Actor {
    func runFrameFilter(
        captureDir: URL,
        parameters: FrameQualityParameters
    ) async throws -> [Int]

    func runBundleAdjustment(
        captureDir: URL,
        frameIndices: [Int],
        progress: @Sendable (Double, String) -> Void
    ) async throws -> (poses: [simd_float4x4], landmarks: [SIMD3<Float>], rmsePx: Float)

    func runCostVolumeMVS(
        captureDir: URL,
        frameIndices: [Int],
        refinedPoses: [simd_float4x4],
        landmarks: [SIMD3<Float>],
        outputSeedPLY: URL,
        progress: @Sendable (Double, String) -> Void
    ) async throws -> (pointCount: Int, depthViews: [Int: CostVolumeMVS.DepthView])
}

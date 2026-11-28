import Foundation

/// Explicit 4-tier metric scale confidence level surfaced in UI and measurement labels.
public enum ScaleConfidenceTier: String, Codable, Sendable, Equatable, Hashable {
    /// Tier A (±1–2%): LiDAR metric depth, known-size AprilTag PnP, or >= 3 RTK control points.
    case tierA = "tier_a_high"
    /// Tier B (±2–5%): Baseline-gated VIO anchors + nonlinear LM joint scale lock + photometric refinement.
    case tierB = "tier_b_standard"
    /// Tier C (±5–12%): Weak prior fallback (e.g. horizontal plane height prior) when parallax/texture is limited.
    case tierC = "tier_c_weak"
    /// Tier D: Uncalibrated relative scale; user should place an AprilTag or apply a known scale bar.
    case tierD = "tier_d_uncalibrated"

    public var displayBadge: String {
        switch self {
        case .tierA: return "高精度尺度 (±1~2%)"
        case .tierB: return "标准米制尺度 (±3%)"
        case .tierC: return "弱先验尺度 (建议定标)"
        case .tierD: return "相对尺度 (未锁定)"
        }
    }

    public var defaultRelativeUncertainty: Double {
        switch self {
        case .tierA: return 0.015
        case .tierB: return 0.035
        case .tierC: return 0.08
        case .tierD: return 0.20
        }
    }
}

/// Stable 3D anchor aggregated across multiple ARKit frames with Welford variance & camera baseline weight.
public struct ScalePriorAnchor: Codable, Sendable, Equatable {
    public let id: UInt64
    public let position: [Double]       // [x, y, z] in ARKit world meters
    public let color: [UInt8]           // [r, g, b]
    public let observations: Int
    public let stdDevMeters: Float
    public let maxBaselineMeters: Float
    public let weight: Float

    public init(
        id: UInt64,
        position: [Double],
        color: [UInt8],
        observations: Int,
        stdDevMeters: Float,
        maxBaselineMeters: Float,
        weight: Float
    ) {
        self.id = id
        self.position = position
        self.color = color
        self.observations = observations
        self.stdDevMeters = stdDevMeters
        self.maxBaselineMeters = maxBaselineMeters
        self.weight = weight
    }
}

/// Known-size AprilTag physical scale observation usable for both Phase 0 evaluation and automatic calibration.
public struct AprilTagScaleObservation: Codable, Sendable, Equatable {
    public let tagID: Int
    public let knownEdgeLengthMeters: Double
    public let observedCenterWorld: [Double]
    public let estimatedScaleFactor: Double

    public init(
        tagID: Int,
        knownEdgeLengthMeters: Double,
        observedCenterWorld: [Double],
        estimatedScaleFactor: Double
    ) {
        self.tagID = tagID
        self.knownEdgeLengthMeters = knownEdgeLengthMeters
        self.observedCenterWorld = observedCenterWorld
        self.estimatedScaleFactor = estimatedScaleFactor
    }
}

/// Generic versioned scale prior container (`raw_capture/scale_priors.bin`),
/// shared by local DepthKit/SpatialFusionCore reconstruction and Cloud COLMAP upload.
public struct ScalePriorBundle: Codable, Sendable, Equatable {
    public let schemaVersion: Int
    public let createdAt: Date
    public let hasLiDARDepth: Bool
    public let totalVIOPathLengthMeters: Double
    public let anchors: [ScalePriorAnchor]
    public let horizontalPlaneHeights: [Double]
    public let aprilTagObservations: [AprilTagScaleObservation]

    public init(
        schemaVersion: Int = 2,
        createdAt: Date = Date(),
        hasLiDARDepth: Bool = false,
        totalVIOPathLengthMeters: Double = 0.0,
        anchors: [ScalePriorAnchor] = [],
        horizontalPlaneHeights: [Double] = [],
        aprilTagObservations: [AprilTagScaleObservation] = []
    ) {
        self.schemaVersion = schemaVersion
        self.createdAt = createdAt
        self.hasLiDARDepth = hasLiDARDepth
        self.totalVIOPathLengthMeters = totalVIOPathLengthMeters
        self.anchors = anchors
        self.horizontalPlaneHeights = horizontalPlaneHeights
        self.aprilTagObservations = aprilTagObservations
    }
}

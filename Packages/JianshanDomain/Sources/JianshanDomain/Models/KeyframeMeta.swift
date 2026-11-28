import Foundation

public struct KeyframeMeta: Identifiable, Codable, Sendable, Equatable {
    public let id: UUID
    public let index: Int
    public let timestamp: Date
    public let imageFilename: String
    /// Column-major 4x4 ARKit world camera transform (16 floats).
    public let cameraTransform: [Float]
    /// Column-major 3x3 camera intrinsics matrix K (9 floats).
    public let intrinsics: [Float]
    /// Normalized IMU gravity vector in world frame (3 floats).
    public let gravityVector: [Float]
    /// Laplacian variance sharpness score.
    public let sharpnessScore: Double
    /// Instantaneous device angular velocity magnitude (rad/s).
    public let angularVelocityRadPerSec: Double
    /// Estimated overlap coverage ratio [0.0, 1.0].
    public let estimatedOverlap: Double
    /// Locked focus lens position [0.0, 1.0].
    public let focusLensPosition: Float
    /// Schema version (nil or 1 = legacy v0.0.2, 2 = v0.1.0 with exposure/depth cache metadata).
    public let schemaVersion: Int?
    /// Camera exposure duration in seconds (for linear-space exposure pre-normalization).
    public let exposureDuration: Double?
    /// Camera exposure offset in EV.
    public let exposureOffset: Float?
    /// Optional high-resolution keyframe image filename captured via `captureHighResolutionFrame`.
    public let highResImageFilename: String?
    /// Optional cached Float16 relative disparity filename (`depths/NNNN_disp.f16`) reused offline.
    public let depthCacheFilename: String?
    /// Optional LiDAR metric depth cache filename (`depths/NNNN_lidar.f16`) for Tier-A / Phase 0 truth.
    public let lidarDepthFilename: String?
    /// Interface/gravity orientation raw code at capture time (0=portrait, 1=landscapeLeft, 2=landscapeRight, 3=upsideDown).
    public let captureOrientationCode: Int?

    public init(
        id: UUID = UUID(),
        index: Int,
        timestamp: Date = Date(),
        imageFilename: String,
        cameraTransform: [Float],
        intrinsics: [Float],
        gravityVector: [Float],
        sharpnessScore: Double,
        angularVelocityRadPerSec: Double,
        estimatedOverlap: Double,
        focusLensPosition: Float,
        schemaVersion: Int? = 2,
        exposureDuration: Double? = nil,
        exposureOffset: Float? = nil,
        highResImageFilename: String? = nil,
        depthCacheFilename: String? = nil,
        lidarDepthFilename: String? = nil,
        captureOrientationCode: Int? = nil
    ) {
        self.id = id
        self.index = index
        self.timestamp = timestamp
        self.imageFilename = imageFilename
        self.cameraTransform = cameraTransform
        self.intrinsics = intrinsics
        self.gravityVector = gravityVector
        self.sharpnessScore = sharpnessScore
        self.angularVelocityRadPerSec = angularVelocityRadPerSec
        self.estimatedOverlap = estimatedOverlap
        self.focusLensPosition = focusLensPosition
        self.schemaVersion = schemaVersion
        self.exposureDuration = exposureDuration
        self.exposureOffset = exposureOffset
        self.highResImageFilename = highResImageFilename
        self.depthCacheFilename = depthCacheFilename
        self.lidarDepthFilename = lidarDepthFilename
        self.captureOrientationCode = captureOrientationCode
    }
}

public enum CaptureQualityWarning: String, Sendable, Equatable {
    case movingTooFast = "移动过快，请放慢脚步"
    case tooClose = "距离过近，请稍后退"
    case lowLight = "光照偏暗，注意画面噪点"
    case motionBlur = "画面轻微模糊，已自动跳过"
    case lowOverlap = "重叠度偏低，请回退补拍"
    case thermalHigh = "设备温度偏高，建议暂停散热"
}

public enum CapturePreviewMode: String, Sendable, CaseIterable, Identifiable {
    case qualityCheckOnly
    case lightweightSparsePreview

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .qualityCheckOnly: return "纯扫描质检"
        case .lightweightSparsePreview: return "轻量化预览"
        }
    }
}

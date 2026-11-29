import Foundation

public enum AccuracyStatus: Codable, Sendable, Equatable, Hashable {
    case uncalibrated
    case relativeScale(scaleUncertaintyPercent: Double)
    case absoluteElevation(rmseMeters: Double)

    public var badgeText: String {
        switch self {
        case .uncalibrated:
            return "未配准"
        case .relativeScale:
            return "相对比例尺"
        case .absoluteElevation(let rmse):
            let cm = rmse * 100.0
            return String(format: "绝对高程 ±%.1fcm", cm)
        }
    }
}

public enum CoordinateReferenceSystem: Codable, Sendable, Equatable, Hashable {
    case wgs84UTM(zone: Int, isNorthern: Bool)
    case cgcs2000GaussKruger3(zone: Int)

    public var epsgCode: Int {
        switch self {
        case .wgs84UTM(let zone, let isNorthern):
            return (isNorthern ? 32600 : 32700) + zone
        case .cgcs2000GaussKruger3(let zone):
            return 4513 + max(0, zone - 25)
        }
    }

    public var displayName: String {
        switch self {
        case .wgs84UTM(let zone, let isNorthern):
            return "WGS84 / UTM \(zone)\(isNorthern ? "N" : "S") (EPSG:\(epsgCode))"
        case .cgcs2000GaussKruger3(let zone):
            return "CGCS2000 / 3°带 \(zone) (EPSG:\(epsgCode))"
        }
    }

    /// Derives the standard CGCS2000 3-degree Gauss-Kruger zone from longitude (e.g. 120°E -> zone 40),
    /// falling back to zone 39 when longitude is invalid or out of China's 3-degree belt range.
    public static func autoCGCS2000Zone3(forLongitude longitude: Double) -> CoordinateReferenceSystem {
        guard longitude.isFinite, longitude >= 73.5, longitude <= 136.5 else {
            return .cgcs2000GaussKruger3(zone: 39)
        }
        let zone = max(25, min(45, Int(((longitude + 1.5) / 3.0).rounded(.down))))
        return .cgcs2000GaussKruger3(zone: zone)
    }
}

public enum ReconstructionQuality: String, Codable, Sendable, CaseIterable, Identifiable {
    case preview
    case standard
    case high

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .preview: return "预览"
        case .standard: return "标准"
        case .high: return "高精度"
        }
    }

    public var subtitle: String {
        switch self {
        case .preview: return "快速验证覆盖范围"
        case .standard: return "均衡速度与细节"
        case .high: return "全分辨率网格重建"
        }
    }
}

public struct TerrainProject: Identifiable, Codable, Sendable, Equatable {
    public let id: UUID
    public var name: String
    public var createdAt: Date
    public var updatedAt: Date
    public var frameCount: Int
    public var accuracyStatus: AccuracyStatus
    public var crs: CoordinateReferenceSystem
    public var bundleFolderName: String
    public var rawModelRelativePath: String?
    public var calibratedModelRelativePath: String?
    public var previewCloudRelativePath: String?
    public var thumbnailRelativePath: String?
    public var elevationMin: Double?
    public var elevationMax: Double?
    public var rawCacheBytes: Int64
    /// Schema version (nil or 1 = legacy v0.0.2, 2 = v0.0.3, 3 = v0.0.4 3DGS + MVS).
    public var schemaVersion: Int?
    /// Explicit 4-tier metric scale confidence level.
    public var scaleConfidenceTier: ScaleConfidenceTier?
    /// Verified metric RMS error against VIO/AprilTag/RTK anchors (meters).
    public var scaleVerificationRMSMeters: Double?
    /// Distinguishes legacy mesh-only projects from v0.0.4 3DGS + GOF-Mesh projects.
    public var assetKind: SpatialAssetKind?
    /// Relative path to primary 3DGS asset (e.g. "outputs/scene.spz").
    public var splatModelRelativePath: String?
    /// Number of trained Gaussians for UI display & memory estimation.
    public var splatCount: Int?
    /// Completed 3DGS training steps (supports incremental "Train More").
    public var trainingIterationsCompleted: Int?
    /// True when an interrupted offline reconstruction checkpoint can be resumed.
    public var hasResumableCheckpoint: Bool?

    public init(
        id: UUID = UUID(),
        name: String,
        createdAt: Date = Date(),
        updatedAt: Date = Date(),
        frameCount: Int = 0,
        accuracyStatus: AccuracyStatus = .uncalibrated,
        crs: CoordinateReferenceSystem = .cgcs2000GaussKruger3(zone: 39),
        bundleFolderName: String? = nil,
        rawModelRelativePath: String? = nil,
        calibratedModelRelativePath: String? = nil,
        previewCloudRelativePath: String? = nil,
        thumbnailRelativePath: String? = nil,
        elevationMin: Double? = nil,
        elevationMax: Double? = nil,
        rawCacheBytes: Int64 = 0,
        schemaVersion: Int? = 3,
        scaleConfidenceTier: ScaleConfidenceTier? = nil,
        scaleVerificationRMSMeters: Double? = nil,
        assetKind: SpatialAssetKind? = nil,
        splatModelRelativePath: String? = nil,
        splatCount: Int? = nil,
        trainingIterationsCompleted: Int? = nil,
        hasResumableCheckpoint: Bool? = nil
    ) {
        self.id = id
        self.name = name
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.frameCount = frameCount
        self.accuracyStatus = accuracyStatus
        self.crs = crs
        let safePrefix = name
            .replacingOccurrences(of: " ", with: "_")
            .replacingOccurrences(of: "/", with: "-")
        self.bundleFolderName = bundleFolderName ?? "\(safePrefix)_\(id.uuidString.prefix(8)).terrainproj"
        self.rawModelRelativePath = rawModelRelativePath
        self.calibratedModelRelativePath = calibratedModelRelativePath
        self.previewCloudRelativePath = previewCloudRelativePath
        self.thumbnailRelativePath = thumbnailRelativePath
        self.elevationMin = elevationMin
        self.elevationMax = elevationMax
        self.rawCacheBytes = rawCacheBytes
        self.schemaVersion = schemaVersion
        self.scaleConfidenceTier = scaleConfidenceTier
        self.scaleVerificationRMSMeters = scaleVerificationRMSMeters
        self.assetKind = assetKind
        self.splatModelRelativePath = splatModelRelativePath
        self.splatCount = splatCount
        self.trainingIterationsCompleted = trainingIterationsCompleted
        self.hasResumableCheckpoint = hasResumableCheckpoint
    }
}

import Foundation

public struct GeodeticCoordinate: Codable, Sendable, Equatable {
    public var latitude: Double
    public var longitude: Double
    public var ellipsoidalHeight: Double

    public init(latitude: Double, longitude: Double, ellipsoidalHeight: Double) {
        self.latitude = latitude
        self.longitude = longitude
        self.ellipsoidalHeight = ellipsoidalHeight
    }
}

public struct ProjectedCoordinate: Codable, Sendable, Equatable {
    public var easting: Double
    public var northing: Double
    public var orthometricHeight: Double

    public init(easting: Double, northing: Double, orthometricHeight: Double) {
        self.easting = easting
        self.northing = northing
        self.orthometricHeight = orthometricHeight
    }

    public var asVector3: [Double] {
        [easting, northing, orthometricHeight]
    }
}

public struct GeoidInfo: Codable, Sendable, Equatable {
    public let modelName: String
    public let undulationMeters: Double

    public init(modelName: String = "EGM2008", undulationMeters: Double) {
        self.modelName = modelName
        self.undulationMeters = undulationMeters
    }
}

public enum GCPSource: String, Codable, Sendable, Equatable {
    case manual
    case aprilTag
    case qrCode
    case rtkBridge
}

public struct ControlPoint: Identifiable, Codable, Sendable, Equatable {
    public let id: UUID
    public var label: String
    public var tagID: Int?
    /// Point position in local reconstructed 3D model coordinates [x, y, z].
    public var localPosition: [Double]
    public var geodetic: GeodeticCoordinate?
    public var projected: ProjectedCoordinate?
    public var geoidUndulation: Double?
    public var residualMeters: Double?
    public var isEnabled: Bool
    /// True when `localPosition` is only a rough visual estimate (e.g., an AprilTag sighting without PnP)
    /// and MUST NOT participate in 7-parameter geodetic fitting.
    public var isEstimated: Bool
    public var source: GCPSource

    public init(
        id: UUID = UUID(),
        label: String,
        tagID: Int? = nil,
        localPosition: [Double],
        geodetic: GeodeticCoordinate? = nil,
        projected: ProjectedCoordinate? = nil,
        geoidUndulation: Double? = nil,
        residualMeters: Double? = nil,
        isEnabled: Bool = true,
        isEstimated: Bool = false,
        source: GCPSource = .manual
    ) {
        self.id = id
        self.label = label
        self.tagID = tagID
        self.localPosition = localPosition
        self.geodetic = geodetic
        self.projected = projected
        self.geoidUndulation = geoidUndulation
        self.residualMeters = residualMeters
        self.isEnabled = isEstimated ? false : isEnabled
        self.isEstimated = isEstimated
        self.source = source
    }

    private enum CodingKeys: String, CodingKey {
        case id, label, tagID, localPosition, geodetic, projected, geoidUndulation, residualMeters, isEnabled, isEstimated, source
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try c.decode(UUID.self, forKey: .id)
        self.label = try c.decode(String.self, forKey: .label)
        self.tagID = try c.decodeIfPresent(Int.self, forKey: .tagID)
        self.localPosition = try c.decode([Double].self, forKey: .localPosition)
        self.geodetic = try c.decodeIfPresent(GeodeticCoordinate.self, forKey: .geodetic)
        self.projected = try c.decodeIfPresent(ProjectedCoordinate.self, forKey: .projected)
        self.geoidUndulation = try c.decodeIfPresent(Double.self, forKey: .geoidUndulation)
        self.residualMeters = try c.decodeIfPresent(Double.self, forKey: .residualMeters)
        self.isEstimated = try c.decodeIfPresent(Bool.self, forKey: .isEstimated) ?? false
        let rawEnabled = try c.decodeIfPresent(Bool.self, forKey: .isEnabled) ?? true
        self.isEnabled = self.isEstimated ? false : rawEnabled
        self.source = try c.decodeIfPresent(GCPSource.self, forKey: .source) ?? .manual
    }

    public var isOutlier: Bool {
        guard let residual = residualMeters else { return false }
        return residual > 0.08
    }
}

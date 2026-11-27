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
        self.isEnabled = isEnabled
        self.source = source
    }

    public var isOutlier: Bool {
        guard let residual = residualMeters else { return false }
        return residual > 0.08
    }
}

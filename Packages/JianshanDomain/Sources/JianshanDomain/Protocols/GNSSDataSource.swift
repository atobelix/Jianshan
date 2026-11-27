import Foundation

public enum RTKFixQuality: Int, Codable, Sendable, Equatable {
    case invalid = 0
    case single = 1      // 单点定位
    case dgnss = 2       // 伪距差分
    case rtkFixed = 4    // RTK 固定解（厘米级）
    case rtkFloat = 5    // RTK 浮点解（分米级）

    public var displayLabel: String {
        switch self {
        case .invalid: return "无解"
        case .single: return "单点"
        case .dgnss: return "差分"
        case .rtkFixed: return "RTK 固定解"
        case .rtkFloat: return "RTK 浮点解"
        }
    }
}

public enum GNSSConnectionState: String, Sendable, Equatable {
    case disconnected
    case connecting
    case connected
    case failed
}

public struct GNSSCoordinate: Sendable, Codable, Equatable {
    public let timestamp: Date
    public let latitude: Double
    public let longitude: Double
    public let ellipsoidalHeight: Double
    public let horizontalAccuracy: Double
    public let verticalAccuracy: Double
    public let fixQuality: RTKFixQuality

    public init(
        timestamp: Date = Date(),
        latitude: Double,
        longitude: Double,
        ellipsoidalHeight: Double,
        horizontalAccuracy: Double,
        verticalAccuracy: Double,
        fixQuality: RTKFixQuality
    ) {
        self.timestamp = timestamp
        self.latitude = latitude
        self.longitude = longitude
        self.ellipsoidalHeight = ellipsoidalHeight
        self.horizontalAccuracy = horizontalAccuracy
        self.verticalAccuracy = verticalAccuracy
        self.fixQuality = fixQuality
    }
}

public protocol GNSSDataSource: Sendable {
    var sourceName: String { get }
    var connectionState: AsyncStream<GNSSConnectionState> { get }
    var coordinateStream: AsyncStream<GNSSCoordinate> { get }
    func connect() async throws
    func disconnect() async
}

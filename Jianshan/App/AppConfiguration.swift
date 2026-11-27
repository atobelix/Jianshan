import Foundation
import Observation
import JianshanDomain

public enum GNSSSourceKind: String, CaseIterable, Identifiable, Codable, Sendable {
    case manual = "手动录入"
    case mockNMEA = "本地 NMEA 模拟"
    case bleRTK = "蓝牙 BLE RTK (方案 B)"
    case tcpRTK = "TCP Socket RTK (方案 B)"

    public var id: String { rawValue }

    public var isExternalLiveRTK: Bool {
        self == .bleRTK || self == .tcpRTK
    }
}

/// Persistent user configuration for RTK data sources, CRS defaults, and optional cloud COLMAP endpoint.
@MainActor
@Observable
public final class AppConfiguration {
    /// Only shown when an external live RTK receiver (BLE/TCP) is explicitly configured.
    public var showRTKStatusCapsule: Bool = false
    public var gnssSourceKind: GNSSSourceKind = .manual
    public var tcpHost: String = "192.168.43.1"
    public var tcpPort: UInt16 = 9001
    public var enableCloudCOLMAP: Bool = false
    public var cloudCOLMAPEndpoint: String = ""
    public var defaultCRS: CoordinateReferenceSystem = .cgcs2000GaussKruger3(zone: 39)
    public var defaultContourIntervalMeters: Float = 0.5

    public init() {
        let defaults = UserDefaults.standard
        if let raw = defaults.string(forKey: "js.gnssSourceKind"),
           let kind = GNSSSourceKind(rawValue: raw) {
            self.gnssSourceKind = kind
            self.showRTKStatusCapsule = kind.isExternalLiveRTK
        }
        if let host = defaults.string(forKey: "js.tcpHost"), !host.isEmpty {
            self.tcpHost = host
        }
        let port = defaults.integer(forKey: "js.tcpPort")
        if port > 0 && port <= Int(UInt16.max) {
            self.tcpPort = UInt16(port)
        }
        self.enableCloudCOLMAP = defaults.bool(forKey: "js.enableCloudCOLMAP")
        self.cloudCOLMAPEndpoint = defaults.string(forKey: "js.cloudCOLMAPEndpoint") ?? ""
    }

    public func persist() {
        let defaults = UserDefaults.standard
        defaults.set(gnssSourceKind.rawValue, forKey: "js.gnssSourceKind")
        defaults.set(tcpHost, forKey: "js.tcpHost")
        defaults.set(Int(tcpPort), forKey: "js.tcpPort")
        defaults.set(enableCloudCOLMAP, forKey: "js.enableCloudCOLMAP")
        defaults.set(cloudCOLMAPEndpoint, forKey: "js.cloudCOLMAPEndpoint")
        self.showRTKStatusCapsule = gnssSourceKind.isExternalLiveRTK
    }
}

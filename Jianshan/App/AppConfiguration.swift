import Foundation
import Observation
import JianshanDomain

public enum GNSSSourceKind: String, CaseIterable, Identifiable, Codable, Sendable {
    case manual = "manual"
    case mockNMEA = "mock_nmea"
    case bleRTK = "ble_rtk"
    case tcpRTK = "tcp_rtk"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .manual: return "手动录入"
        case .mockNMEA: return "本地 NMEA 模拟"
        case .bleRTK: return "蓝牙 BLE RTK (方案 B)"
        case .tcpRTK: return "TCP Socket RTK (方案 B)"
        }
    }

    public var isExternalLiveRTK: Bool {
        self == .bleRTK || self == .tcpRTK
    }

    /// Supports both stable English keys and legacy Chinese raw values for seamless migration.
    public init?(persistedRaw: String) {
        if let direct = GNSSSourceKind(rawValue: persistedRaw) {
            self = direct
            return
        }
        switch persistedRaw {
        case "手动录入": self = .manual
        case "本地 NMEA 模拟": self = .mockNMEA
        case "蓝牙 BLE RTK (方案 B)": self = .bleRTK
        case "TCP Socket RTK (方案 B)": self = .tcpRTK
        default: return nil
        }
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
    public var featureFlags: JianshanFeatureFlags = .v010Default

    public init() {
        let defaults = UserDefaults.standard
        if let raw = defaults.string(forKey: "js.gnssSourceKind"),
           let kind = GNSSSourceKind(persistedRaw: raw) {
            self.gnssSourceKind = kind
            self.showRTKStatusCapsule = kind.isExternalLiveRTK
        }
        if defaults.object(forKey: "js.lastLongitude") != nil {
            let lon = defaults.double(forKey: "js.lastLongitude")
            self.defaultCRS = CoordinateReferenceSystem.autoCGCS2000Zone3(forLongitude: lon)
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

    public func updateDefaultCRS(forLongitude longitude: Double) {
        guard longitude.isFinite else { return }
        defaultCRS = CoordinateReferenceSystem.autoCGCS2000Zone3(forLongitude: longitude)
        UserDefaults.standard.set(longitude, forKey: "js.lastLongitude")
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

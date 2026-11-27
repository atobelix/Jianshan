import Foundation
import JianshanDomain

/// Global application configuration and feature toggles.
public struct AppConfiguration: Sendable {
    public var showRTKStatusCapsule: Bool = true
    public var enableCloudCOLMAP: Bool = false
    public var defaultCRS: CoordinateReferenceSystem = .cgcs2000GaussKruger3(zone: 39)
    public var defaultContourIntervalMeters: Float = 0.5

    public static let `default` = AppConfiguration()
}

import Foundation
import os

/// Centralized structured logging facade backed by Apple Unified Logging (`os.Logger`).
public enum JianshanLog {
    private static let subsystem = "com.jianshan.Jianshan"

    public static let capture = Logger(subsystem: subsystem, category: "Capture")
    public static let storage = Logger(subsystem: subsystem, category: "Storage")
    public static let reconstruction = Logger(subsystem: subsystem, category: "Reconstruction")
    public static let geodesy = Logger(subsystem: subsystem, category: "Geodesy")
    public static let rendering = Logger(subsystem: subsystem, category: "Rendering")
    public static let rtk = Logger(subsystem: subsystem, category: "RTK")
    public static let ui = Logger(subsystem: subsystem, category: "UI")
}

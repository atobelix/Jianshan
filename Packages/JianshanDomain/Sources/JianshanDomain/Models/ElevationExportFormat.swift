import Foundation

public enum ElevationExportFormat: String, Codable, Sendable, CaseIterable, Identifiable {
    case spz
    case ply3dgs
    case las
    case obj
    case usdz
    case dxf
    case pdfReport

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .spz: return "3DGS 高斯场景 (.spz)"
        case .ply3dgs: return "3DGS 高斯点云 (.ply)"
        case .las: return "LAS 测绘点云 (.las)"
        case .obj: return "OBJ 三维网格 (.obj)"
        case .usdz: return "USDZ 模型 (.usdz)"
        case .dxf: return "DXF 等高线 (.dxf)"
        case .pdfReport: return "精度与高程报告 (.pdf)"
        }
    }

    public var fileExtension: String {
        switch self {
        case .spz: return "spz"
        case .ply3dgs: return "ply"
        case .las: return "las"
        case .obj: return "obj"
        case .usdz: return "usdz"
        case .dxf: return "dxf"
        case .pdfReport: return "pdf"
        }
    }
}

public struct ElevationProbeReading: Identifiable, Sendable, Equatable {
    public let id: UUID
    public let localPoint: [Double]
    public let easting: Double
    public let northing: Double
    public let orthometricHeight: Double
    public let isCalibrated: Bool

    public init(
        id: UUID = UUID(),
        localPoint: [Double],
        easting: Double,
        northing: Double,
        orthometricHeight: Double,
        isCalibrated: Bool
    ) {
        self.id = id
        self.localPoint = localPoint
        self.easting = easting
        self.northing = northing
        self.orthometricHeight = orthometricHeight
        self.isCalibrated = isCalibrated
    }
}

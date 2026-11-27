import Foundation

public protocol ProjectStore: Sendable {
    func listProjects() async throws -> [TerrainProject]
    func createProject(name: String, crs: CoordinateReferenceSystem) async throws -> TerrainProject
    func loadProject(id: UUID) async throws -> TerrainProject
    func saveProject(_ project: TerrainProject) async throws
    func deleteProject(id: UUID) async throws
    func projectBundleURL(for project: TerrainProject) async -> URL
    func framesDirectoryURL(for project: TerrainProject) async -> URL
    func appendKeyframe(_ meta: KeyframeMeta, imageData: Data, to project: TerrainProject) async throws -> TerrainProject
    func loadKeyframes(for project: TerrainProject) async throws -> [KeyframeMeta]
    func loadCalibration(for project: TerrainProject) async throws -> CalibrationRecord
    func saveCalibration(_ record: CalibrationRecord, for project: TerrainProject) async throws
    func clearRawCaptureCache(for project: TerrainProject) async throws -> TerrainProject
}

public enum GeodesyError: LocalizedError, Sendable {
    case insufficientControlPoints(minimum: Int)
    case degenerateGeometry
    case svdFailure(Int32)
    case invalidCoordinate

    public var errorDescription: String? {
        switch self {
        case .insufficientControlPoints(let minCount):
            return "至少需要 \(minCount) 个有效控制点才能解算七参数变换。"
        case .degenerateGeometry:
            return "控制点共线或分布退化，无法求解稳定旋转与尺度。"
        case .svdFailure(let code):
            return "奇异值分解 (SVD) 求解失败，错误码：\(code)。"
        case .invalidCoordinate:
            return "输入坐标格式无效或超出投影范围。"
        }
    }
}

public protocol GeodesySolver: Sendable {
    func geoidUndulation(latitude: Double, longitude: Double) -> GeoidInfo
    func project(geodetic: GeodeticCoordinate, to crs: CoordinateReferenceSystem) throws -> ProjectedCoordinate
    func solveUmeyama(controlPoints: [ControlPoint]) throws -> Transform7P
}

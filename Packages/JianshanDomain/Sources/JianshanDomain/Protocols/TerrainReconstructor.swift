import Foundation

public enum ReconstructionStage: String, Sendable, Equatable {
    case preparing
    case filteringOutliers
    case matchingFeatures
    case denseReconstruction
    case smoothingIterations
    case texturing
    case pausedForThermal
    case completed
    case cancelled
}

public struct ReconstructionProgress: Sendable, Equatable {
    public let fractionCompleted: Double
    public let stage: ReconstructionStage
    public let iterationIndex: Int?
    public let totalIterations: Int?
    public let estimatedRemainingSeconds: TimeInterval?
    public let message: String
    public let outputModelURL: URL?
    /// Intermediate 3D mesh emitted during iterative refinement for live 3D viewport visualization.
    public let previewMesh: TerrainMesh?
    /// Camera trajectory poses (4x4 column-major 16 floats each) and active pose index for replay animation.
    public let cameraTrajectory: [[Float]]?
    public let activeCameraIndex: Int?

    public init(
        fractionCompleted: Double,
        stage: ReconstructionStage,
        iterationIndex: Int? = nil,
        totalIterations: Int? = nil,
        estimatedRemainingSeconds: TimeInterval? = nil,
        message: String,
        outputModelURL: URL? = nil,
        previewMesh: TerrainMesh? = nil,
        cameraTrajectory: [[Float]]? = nil,
        activeCameraIndex: Int? = nil
    ) {
        self.fractionCompleted = fractionCompleted
        self.stage = stage
        self.iterationIndex = iterationIndex
        self.totalIterations = totalIterations
        self.estimatedRemainingSeconds = estimatedRemainingSeconds
        self.message = message
        self.outputModelURL = outputModelURL
        self.previewMesh = previewMesh
        self.cameraTrajectory = cameraTrajectory
        self.activeCameraIndex = activeCameraIndex
    }
}

public enum ReconstructionError: LocalizedError, Sendable {
    case deviceNotSupported
    case insufficientFrames(minimumRequired: Int)
    case thermalShutdown
    case sessionFailed(String)
    case cloudEndpointNotConfigured

    public var errorDescription: String? {
        switch self {
        case .deviceNotSupported:
            return "当前设备不支持端侧 Object Capture，且未找到可用的扫描点云。"
        case .insufficientFrames(let minCount):
            return "有效关键帧或稳定特征点不足（建议至少采集 \(minCount) 帧以上）。"
        case .thermalShutdown:
            return "设备温度过高，重建已自动暂停，请散热后继续。"
        case .sessionFailed(let reason):
            return "建模过程失败：\(reason)"
        case .cloudEndpointNotConfigured:
            return "尚未配置云端 COLMAP 重建服务地址。"
        }
    }
}

public protocol TerrainReconstructor: Sendable {
    var engineName: String { get }
    func reconstruct(
        inputFramesDirectory: URL,
        outputModelURL: URL,
        quality: ReconstructionQuality
    ) -> AsyncThrowingStream<ReconstructionProgress, Error>
    func cancel() async
}

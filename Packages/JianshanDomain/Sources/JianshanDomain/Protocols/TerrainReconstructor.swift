import Foundation

public enum ReconstructionStage: String, Sendable, Equatable {
    case preparing
    case matchingFeatures
    case denseReconstruction
    case texturing
    case pausedForThermal
    case completed
    case cancelled
}

public struct ReconstructionProgress: Sendable, Equatable {
    public let fractionCompleted: Double
    public let stage: ReconstructionStage
    public let estimatedRemainingSeconds: TimeInterval?
    public let message: String
    public let outputModelURL: URL?

    public init(
        fractionCompleted: Double,
        stage: ReconstructionStage,
        estimatedRemainingSeconds: TimeInterval? = nil,
        message: String,
        outputModelURL: URL? = nil
    ) {
        self.fractionCompleted = fractionCompleted
        self.stage = stage
        self.estimatedRemainingSeconds = estimatedRemainingSeconds
        self.message = message
        self.outputModelURL = outputModelURL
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
            return "当前设备不支持端侧 Object Capture 摄影建模，请切换至云端建模引擎。"
        case .insufficientFrames(let minCount):
            return "有效关键帧不足（至少需要 \(minCount) 张照片）。"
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

import Foundation
import simd
import JianshanDomain

/// Hardware memory tier used to enforce strict Jetsam-safe budgets (RFC v3.0 §11.1).
public enum DeviceMemoryTier: String, Codable, Sendable, Equatable {
    case tier4GB
    case tier6GB
    case tier8GBPlus

    public static func detectCurrent() -> DeviceMemoryTier {
        let bytes = ProcessInfo.processInfo.physicalMemory
        let gb = Double(bytes) / 1_073_741_824.0
        if gb < 5.0 { return .tier4GB }
        if gb < 7.0 { return .tier6GB }
        return .tier8GBPlus
    }

    public var maxGaussians: Int {
        switch self {
        case .tier4GB: return 120_000
        case .tier6GB: return 250_000
        case .tier8GBPlus: return 400_000
        }
    }

    public var trainingLongSidePx: Int {
        switch self {
        case .tier4GB: return 720
        case .tier6GB: return 960
        case .tier8GBPlus: return 1080
        }
    }

    public var maxTSDFVoxels: Int {
        switch self {
        case .tier4GB: return 8_000_000
        case .tier6GB: return 16_000_000
        case .tier8GBPlus: return 32_000_000
        }
    }
}

/// Configuration for on-device 3DGS training (RFC v3.0 §7.1).
public struct GaussianTrainingConfiguration: Codable, Sendable, Equatable {
    public var targetIterations: Int
    public var maxGaussians: Int
    public var trainingLongSidePx: Int
    public var shDegree: Int
    public var enablePPISPExposureComp: Bool
    public var enableGOFGeometryReg: Bool
    public var checkpointIntervalSteps: Int
    public var previewIntervalSteps: Int

    public init(
        quality: ReconstructionQuality = .standard,
        memoryTier: DeviceMemoryTier = .detectCurrent()
    ) {
        switch quality {
        case .preview:
            self.targetIterations = 800
            self.maxGaussians = min(120_000, memoryTier.maxGaussians)
        case .standard:
            self.targetIterations = 1200
            self.maxGaussians = min(220_000, memoryTier.maxGaussians)
        case .high:
            self.targetIterations = 2400
            self.maxGaussians = min(350_000, memoryTier.maxGaussians)
        }
        self.trainingLongSidePx = memoryTier.trainingLongSidePx
        self.shDegree = 2
        self.enablePPISPExposureComp = true
        self.enableGOFGeometryReg = true
        self.checkpointIntervalSteps = 250
        self.previewIntervalSteps = 100
    }
}

/// Metrics emitted after a training step batch.
public struct GaussianStepMetrics: Sendable, Equatable {
    public let iteration: Int
    public let totalIterations: Int
    public let splatCount: Int
    public let loss: Float
    public let msPerStep: Double

    public init(
        iteration: Int,
        totalIterations: Int,
        splatCount: Int,
        loss: Float,
        msPerStep: Double
    ) {
        self.iteration = iteration
        self.totalIterations = totalIterations
        self.splatCount = splatCount
        self.loss = loss
        self.msPerStep = msPerStep
    }
}

/// Rendered GOF (T = 0.5) surface depth view used for TSDF mesh extraction (RFC v3.0 §8.1).
public struct SurfaceDepthView: Sendable {
    public let width: Int
    public let height: Int
    public let intrinsics: SIMD4<Float>
    public let cameraToWorld: simd_float4x4
    /// Row-major camera-space depth in meters (`<= 0` for background / invalid pixels).
    public let depthMeters: [Float]
    /// Row-major RGB uint8 `[width * height * 3]` aligned with `depthMeters`.
    public let rgbBytes: [UInt8]

    public init(
        width: Int,
        height: Int,
        intrinsics: SIMD4<Float>,
        cameraToWorld: simd_float4x4,
        depthMeters: [Float],
        rgbBytes: [UInt8]
    ) {
        self.width = width
        self.height = height
        self.intrinsics = intrinsics
        self.cameraToWorld = cameraToWorld
        self.depthMeters = depthMeters
        self.rgbBytes = rgbBytes
    }
}

/// Pluggable on-device 3DGS training engine contract (RFC v3.0 §7.1).
public protocol GaussianTrainerEngine: Actor {
    func prepare(
        datasetURL: URL,
        seedCloudURL: URL,
        config: GaussianTrainingConfiguration
    ) async throws

    func resumeIfAvailable(checkpointURL: URL) async throws -> Int
    func stepBatch(count: Int) async throws -> GaussianStepMetrics
    func renderPreviewRGBA(cameraIndex: Int) async throws -> (data: Data, width: Int, height: Int)
    func saveCheckpoint(to url: URL) async throws
    func exportPLY(to url: URL) async throws
    func exportSPZ(to url: URL) async throws
    func renderSurfaceDepthViews() async throws -> [SurfaceDepthView]
}

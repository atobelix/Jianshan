import Foundation

/// Distinguishes legacy mesh-only projects from v0.0.4 3DGS + GOF-Mesh projects (RFC v3.0 §10.3).
public enum SpatialAssetKind: String, Codable, Sendable, Equatable, Hashable {
    case legacyMeshOnly
    case gaussianSplatOnly
    case dualSplatAndMesh
}

/// Ordered pipeline stages persisted in `reconstruction/checkpoint.json` (RFC v3.0 Appendix C.2).
public enum PipelineStageID: Int, Codable, Sendable, Comparable, Hashable {
    case notStarted = 0
    case stage1FrameFilterDone = 1
    case stage2BundleAdjustmentDone = 2
    case stage3DenseMVSDone = 3
    case stage4GaussianTrainingInProgress = 4
    case stage4GaussianTrainingDone = 5
    case stage5MeshExtractionDone = 6

    public static func < (lhs: Self, rhs: Self) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

/// Resumable offline reconstruction checkpoint persisted across app suspensions and thermal pauses.
public struct ReconstructionCheckpoint: Codable, Sendable, Equatable {
    public let schemaVersion: Int
    public let projectID: UUID
    public let configHash: String
    public var completedStage: PipelineStageID
    public var trainingStepCompleted: Int
    public var trainingTargetSteps: Int
    public var currentGaussianCount: Int
    public var lastSavedAt: Date
    public var pauseReason: String?

    public var stage1FilteredFile: String?
    public var stage2RefinedPosesFile: String?
    public var stage3SeedCloudFile: String?
    public var stage4TrainerCheckpointFile: String?

    public init(
        schemaVersion: Int = 3,
        projectID: UUID,
        configHash: String,
        completedStage: PipelineStageID = .notStarted,
        trainingStepCompleted: Int = 0,
        trainingTargetSteps: Int = 0,
        currentGaussianCount: Int = 0,
        lastSavedAt: Date = Date(),
        pauseReason: String? = nil,
        stage1FilteredFile: String? = nil,
        stage2RefinedPosesFile: String? = nil,
        stage3SeedCloudFile: String? = nil,
        stage4TrainerCheckpointFile: String? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.projectID = projectID
        self.configHash = configHash
        self.completedStage = completedStage
        self.trainingStepCompleted = trainingStepCompleted
        self.trainingTargetSteps = trainingTargetSteps
        self.currentGaussianCount = currentGaussianCount
        self.lastSavedAt = lastSavedAt
        self.pauseReason = pauseReason
        self.stage1FilteredFile = stage1FilteredFile
        self.stage2RefinedPosesFile = stage2RefinedPosesFile
        self.stage3SeedCloudFile = stage3SeedCloudFile
        self.stage4TrainerCheckpointFile = stage4TrainerCheckpointFile
    }
}

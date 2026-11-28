import Foundation
import Observation
import JianshanDomain
import CaptureEngine

@MainActor
@Observable
public final class CaptureHUDViewModel {
    public var project: TerrainProject
    public var capturedFrames: Int
    public var isRecording = false
    public var warning: CaptureQualityWarning?
    public var estimatedOverlap: Double = 1.0
    public var verifiedPointCount: Int = 0
    public var coverageAreaSqMeters: Double = 0.0
    public var rtkFixQuality: RTKFixQuality = .invalid
    public var detectedTagCount: Int = 0
    public var isPlaneCalibrated = false
    public var baselineProgress: Double = 0.0
    public var activeLiveChunks: Int = 0
    public var isExposureLocked = false

    public let coordinator = ARCaptureCoordinator()
    private let projectStore: any ProjectStore
    private let gnssSource: (any GNSSDataSource)?
    private var gnssTask: Task<Void, Never>?

    public init(
        project: TerrainProject,
        projectStore: any ProjectStore,
        gnssSource: (any GNSSDataSource)?
    ) {
        self.project = project
        self.capturedFrames = project.frameCount
        self.projectStore = projectStore
        self.gnssSource = gnssSource
    }

    public func start() {
        coordinator.onTelemetryUpdate = { [weak self] telemetry in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.capturedFrames = telemetry.capturedFrames
                self.warning = telemetry.warning
                self.estimatedOverlap = telemetry.estimatedOverlap
                self.verifiedPointCount = telemetry.verifiedPointCount
                self.coverageAreaSqMeters = telemetry.coverageAreaSqMeters
                self.detectedTagCount = telemetry.detectedTagIDs.count
                self.isPlaneCalibrated = telemetry.isPlaneCalibrated
                self.baselineProgress = telemetry.baselineProgress
                self.activeLiveChunks = telemetry.activeLiveChunks
                self.isExposureLocked = telemetry.isExposureLocked
            }
        }
        coordinator.onProjectUpdated = { [weak self] updated in
            Task { @MainActor [weak self] in
                self?.project = updated
            }
        }
        coordinator.startSession(
            project: project,
            projectStore: projectStore,
            existingFrameCount: project.frameCount
        )

        if let gnssSource {
            gnssTask = Task {
                try? await gnssSource.connect()
                for await coord in gnssSource.coordinateStream {
                    self.rtkFixQuality = coord.fixQuality
                }
            }
        }
    }

    public func stopAndFlush() async -> TerrainProject {
        gnssTask?.cancel()
        if let gnssSource {
            await gnssSource.disconnect()
        }
        if let flushed = await coordinator.stopSessionAndFlush() {
            self.project = flushed
            return flushed
        }
        return project
    }

    public func toggleRecording() {
        isRecording.toggle()
        coordinator.setRecording(isRecording)
    }

    public func toggleExposureLock() {
        coordinator.toggleExposureLock()
    }
}

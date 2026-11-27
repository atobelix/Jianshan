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
    public var isAutoCapture = true
    public var previewMode: CapturePreviewMode = .qualityCheckOnly
    public var isFocusLocked = false
    public var warning: CaptureQualityWarning?
    public var estimatedOverlap: Double = 1.0
    public var thermalLabel: String = "正常"
    public var freeStorageText: String = "—"
    public var rtkFixQuality: RTKFixQuality = .invalid
    public var detectedTagCount: Int = 0
    public var latestGNSS: GNSSCoordinate?

    public let coordinator = ARCaptureCoordinator()
    private let projectStore: any ProjectStore
    private let gnssSource: any GNSSDataSource
    private var gnssTask: Task<Void, Never>?

    public init(
        project: TerrainProject,
        projectStore: any ProjectStore,
        gnssSource: any GNSSDataSource
    ) {
        self.project = project
        self.capturedFrames = project.frameCount
        self.projectStore = projectStore
        self.gnssSource = gnssSource
        self.freeStorageText = Self.readFreeStorage()
    }

    public func start() {
        coordinator.onTelemetryUpdate = { [weak self] telemetry in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.capturedFrames = telemetry.capturedFrames
                self.warning = telemetry.warning
                self.isFocusLocked = telemetry.isFocusLocked
                self.estimatedOverlap = telemetry.estimatedOverlap
                self.thermalLabel = Self.describeThermal(telemetry.thermalState)
                self.detectedTagCount = telemetry.detectedTagIDs.count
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

        gnssTask = Task {
            try? await gnssSource.connect()
            for await coord in gnssSource.coordinateStream {
                self.latestGNSS = coord
                self.rtkFixQuality = coord.fixQuality
            }
        }
    }

    public func stopAndFlush() async -> TerrainProject {
        gnssTask?.cancel()
        await gnssSource.disconnect()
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

    public func toggleAutoCapture() {
        isAutoCapture.toggle()
        coordinator.setAutoCapture(isAutoCapture)
    }

    public func setPreviewMode(_ mode: CapturePreviewMode) {
        previewMode = mode
        coordinator.setPreviewMode(mode)
    }

    public func lockIntrinsics() {
        isFocusLocked = coordinator.lockCameraIntrinsics()
    }

    public func triggerManualCapture() {
        coordinator.triggerManualShot()
    }

    private static func describeThermal(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: return "正常"
        case .fair: return "微温"
        case .serious: return "偏热"
        case .critical: return "过热"
        @unknown default: return "正常"
        }
    }

    private static func readFreeStorage() -> String {
        let home = URL(fileURLWithPath: NSHomeDirectory())
        if let values = try? home.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let bytes = values.volumeAvailableCapacityForImportantUsage {
            return ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
        }
        return "—"
    }
}

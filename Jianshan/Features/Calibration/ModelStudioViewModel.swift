import Foundation
import Observation
import JianshanDomain
import GeodesyEngine
import RenderingEngine
import ProjectStorage

public enum StudioInteractionMode: String, CaseIterable, Identifiable {
    case probe = "高程探针"
    case measureDistance = "距离测量"
    case pickGCP = "表面打点"
    case scaleBar = "标尺定标"

    public var id: String { rawValue }
}

@MainActor
@Observable
public final class ModelStudioViewModel {
    public var project: TerrainProject
    public var renderMode: TerrainRenderMode = .realColor
    public var interactionMode: StudioInteractionMode = .probe
    public var selectedQuality: ReconstructionQuality = .standard
    public var reconstructionProgress: ReconstructionProgress?
    public var isReconstructing = false
    public var hasReconstructedMesh = false
    public var hasGaussianSplat = false

    public var calibration = CalibrationRecord()
    public var latestProbe: ElevationProbeReading?
    public var latestGNSS: GNSSCoordinate?
    public var pendingNewGCP: ControlPoint?
    public var scaleBarPoints: [[Double]] = []
    public var showingScaleBarPrompt = false
    public var measureStartPoint: [Double]?
    public var measuredDistanceMeters: Double?
    public var measuredUncertaintyMeters: Double?

    public var contourInterval: Float = 0.5
    public var showContours: Bool = true
    public var exportedFileURL: URL?
    public var statusMessage: String?
    public var errorMessage: String?

    public let sceneController = TerrainSceneController()
    public let gaussianController = GaussianViewportController()

    private let container: DIContainer
    private let umeyama = UmeyamaSolver()
    private var reconTask: Task<Void, Never>?
    private var gnssTask: Task<Void, Never>?
    private var activeGNSSSource: (any GNSSDataSource)?

    public init(container: DIContainer, project: TerrainProject) {
        self.container = container
        self.project = project
        self.contourInterval = container.configuration.defaultContourIntervalMeters
    }

    public func loadInitialState() async {
        do {
            calibration = try await container.projectStore.loadCalibration(for: project)
            if let transform = calibration.transform { sceneController.setCalibrationTransform(transform) }
            await loadBestAvailableModel()
            sceneController.setRenderMode(renderMode)
            sceneController.renderControlPointPins(calibration.controlPoints)
            if container.configuration.gnssSourceKind != .manual { startGNSSListener() }
        } catch {
            JianshanLog.ui.error("Failed to load initial studio state: \(error.localizedDescription, privacy: .public)")
            errorMessage = error.localizedDescription
        }
    }

    public func stopListeners() {
        reconTask?.cancel()
        gnssTask?.cancel()
        if let src = activeGNSSSource { Task { await src.disconnect() } }
    }

    private func startGNSSListener() {
        let src = container.makeGNSSSource()
        self.activeGNSSSource = src
        gnssTask = Task {
            do {
                try await src.connect()
            } catch {
                JianshanLog.rtk.error("GNSS connect failed: \(error.localizedDescription, privacy: .public)")
                return
            }
            for await coord in src.coordinateStream {
                self.latestGNSS = coord
                container.configuration.updateDefaultCRS(forLongitude: coord.longitude)
            }
        }
    }

    private func loadBestAvailableModel() async {
        let bundle = await container.projectStore.projectBundleURL(for: project)
        for rel in [project.splatModelRelativePath, "outputs/scene.spz", "outputs/scene.ply"].compactMap({ $0 }) {
            let url = bundle.appendingPathComponent(rel)
            if FileManager.default.fileExists(atPath: url.path) {
                gaussianController.loadSplat(at: url); hasGaussianSplat = true; break
            }
        }
        for rel in [project.calibratedModelRelativePath, project.rawModelRelativePath, "outputs/raw_mesh.obj"].compactMap({ $0 }) {
            let url = bundle.appendingPathComponent(rel)
            if FileManager.default.fileExists(atPath: url.path) {
                sceneController.loadModel(at: url); hasReconstructedMesh = sceneController.hasLoadedModel; return
            }
        }
        if let previewRel = project.previewCloudRelativePath {
            let url = bundle.appendingPathComponent(previewRel)
            if FileManager.default.fileExists(atPath: url.path) { sceneController.loadModel(at: url) }
        }
        hasReconstructedMesh = false
    }

    public func setRenderMode(_ mode: TerrainRenderMode) {
        self.renderMode = mode
        sceneController.setRenderMode(mode)
    }

    public func handleCanvasTap(at screenPoint: CGPoint) {
        guard !isReconstructing else { return }
        guard let reading = sceneController.probeElevation(at: screenPoint, snapToVertex: interactionMode == .measureDistance) else {
            return
        }
        applyProbeReading(reading)
    }

    /// Screen-center crosshair measurement trigger (Review Item H: zero finger occlusion + BVH vertex snap).
    public func captureCrosshairPoint() {
        guard !isReconstructing, let reading = sceneController.probeScreenCenter(snapToVertex: true) else { return }
        applyProbeReading(reading)
    }

    private func applyProbeReading(_ reading: ElevationProbeReading) {

        switch interactionMode {
        case .probe:
            latestProbe = reading
        case .measureDistance:
            if let start = measureStartPoint {
                let pA = calibration.transform?.apply(to: start) ?? start
                let pB = calibration.transform?.apply(to: reading.localPoint) ?? reading.localPoint
                let dx = pB[0] - pA[0], dy = pB[1] - pA[1], dz = pB[2] - pA[2]
                let dist = sqrt(dx * dx + dy * dy + dz * dz)
                measuredDistanceMeters = dist
                let relUnc = project.scaleConfidenceTier?.defaultRelativeUncertainty ?? 0.05
                let baseRMS = project.scaleVerificationRMSMeters ?? 0.0
                measuredUncertaintyMeters = max(baseRMS, dist * relUnc)
                sceneController.renderMeasurementLine(from: start, to: reading.localPoint)
                measureStartPoint = nil
            } else {
                measuredDistanceMeters = nil
                measuredUncertaintyMeters = nil
                measureStartPoint = reading.localPoint
                sceneController.renderMeasurementLine(from: reading.localPoint, to: nil)
            }
        case .pickGCP:
            let nextIdx = calibration.controlPoints.count + 1
            pendingNewGCP = ControlPoint(
                label: "GCP-\(nextIdx)",
                localPosition: reading.localPoint,
                source: .manual
            )
            interactionMode = .probe
        case .scaleBar:
            scaleBarPoints.append(reading.localPoint)
            if scaleBarPoints.count == 1 {
                statusMessage = "已选起点，请点击标尺终点"
            } else if scaleBarPoints.count >= 2 {
                showingScaleBarPrompt = true
            }
        }
    }

    public func applyKnownScaleBar(distanceMeters: Double) async {
        guard scaleBarPoints.count >= 2 else { return }
        defer {
            scaleBarPoints.removeAll()
            interactionMode = .probe
        }
        do {
            // Evaluate baseline in current calibrated space if a transform already exists,
            // then compose the incremental scale factor into calibration.transform so measurements update immediately.
            let p0 = calibration.transform?.apply(to: scaleBarPoints[0]) ?? scaleBarPoints[0]
            let p1 = calibration.transform?.apply(to: scaleBarPoints[1]) ?? scaleBarPoints[1]
            let factor = try umeyama.solveKnownBaselineScale(
                pointA: p0,
                pointB: p1,
                knownDistanceMeters: distanceMeters
            )
            let newTransform: Transform7P
            if let existing = calibration.transform {
                newTransform = Transform7P(
                    scale: existing.scale * factor,
                    rotation: existing.rotation,
                    translation: existing.translation.map { $0 * factor },
                    rmseMeters: max(0.005, distanceMeters * 0.01),
                    perPointResiduals: existing.perPointResiduals
                )
            } else {
                newTransform = Transform7P(
                    scale: factor,
                    rotation: [
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0]
                    ],
                    translation: [0.0, 0.0, 0.0],
                    rmseMeters: max(0.005, distanceMeters * 0.01),
                    perPointResiduals: [:]
                )
            }
            calibration.transform = newTransform
            calibration.updatedAt = Date()
            try await container.projectStore.saveCalibration(calibration, for: project)
            sceneController.setCalibrationTransform(newTransform)

            var updated = project
            updated.accuracyStatus = .relativeScale(scaleUncertaintyPercent: 1.0)
            updated.scaleConfidenceTier = .tierA
            updated.scaleVerificationRMSMeters = newTransform.rmseMeters
            updated.updatedAt = Date()
            try await container.projectStore.saveProject(updated)
            self.project = updated
            statusMessage = String(format: "比例尺定标已生效 (s = %.3f)", newTransform.scale)
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func clearMeasurement() {
        measureStartPoint = nil
        measuredDistanceMeters = nil
        measuredUncertaintyMeters = nil
        sceneController.clearMeasurementLine()
    }

    public func toggleMeasureMode() {
        if interactionMode == .measureDistance {
            clearMeasurement()
            interactionMode = .probe
        } else {
            clearMeasurement()
            latestProbe = nil
            interactionMode = .measureDistance
        }
    }

    public func startReconstruction() {
        guard !isReconstructing else { return }
        isReconstructing = true
        errorMessage = nil
        statusMessage = nil

        reconTask = Task {
            let stream = await container.reconstructUseCase.execute(
                project: project,
                quality: selectedQuality
            )
            do {
                for try await progress in stream {
                    self.reconstructionProgress = progress
                    if let outputURL = progress.outputModelURL {
                        var updated = self.project
                        let ext = outputURL.pathExtension.lowercased()
                        if ext == "spz" || ext == "splat" {
                            updated.assetKind = .dualSplatAndMesh
                            updated.splatModelRelativePath = "outputs/\(outputURL.lastPathComponent)"
                            updated.rawModelRelativePath = "outputs/raw_mesh.obj"
                            self.gaussianController.loadSplat(at: outputURL); self.hasGaussianSplat = true
                        } else {
                            updated.rawModelRelativePath = "reconstruction/\(outputURL.lastPathComponent)"
                        }
                        updated.updatedAt = Date()
                        try? await self.container.projectStore.saveProject(updated)
                        self.project = updated
                        let bundle = await self.container.projectStore.projectBundleURL(for: updated)
                        if let meshRel = updated.rawModelRelativePath { self.sceneController.loadModel(at: bundle.appendingPathComponent(meshRel)) }
                        self.sceneController.setRenderMode(self.renderMode)
                        self.sceneController.updateCameraTrajectory(nil, activeIndex: nil)
                        self.hasReconstructedMesh = true
                    } else if let previewMesh = progress.previewMesh {
                        self.sceneController.updatePreviewMesh(previewMesh)
                        self.sceneController.setRenderMode(self.renderMode)
                        self.sceneController.updateCameraTrajectory(progress.cameraTrajectory, activeIndex: progress.activeCameraIndex)
                    }
                }
            } catch {
                self.errorMessage = error.localizedDescription
            }
            self.isReconstructing = false
        }
    }

    public func cancelReconstruction() {
        reconTask?.cancel()
        Task {
            await container.reconstructUseCase.cancel()
            self.isReconstructing = false
        }
    }

    public func saveControlPoint(_ point: ControlPoint) async {
        if let idx = calibration.controlPoints.firstIndex(where: { $0.id == point.id }) {
            calibration.controlPoints[idx] = point
        } else {
            calibration.controlPoints.append(point)
        }
        calibration.updatedAt = Date()
        try? await container.projectStore.saveCalibration(calibration, for: project)
        sceneController.renderControlPointPins(calibration.controlPoints)
    }

    public func deleteControlPoint(id: UUID) async {
        calibration.controlPoints.removeAll { $0.id == id }
        try? await container.projectStore.saveCalibration(calibration, for: project)
        sceneController.renderControlPointPins(calibration.controlPoints)
    }

    public func focusOnControlPoint(_ point: ControlPoint) {
        sceneController.focusOnLocalPoint(point.localPosition)
    }

    public func solveGeoreferencing() async {
        errorMessage = nil
        do {
            let (updatedProject, updatedRecord) = try await container.georeferenceUseCase.execute(
                project: project,
                controlPoints: calibration.controlPoints
            )
            var finalProject = updatedProject
            self.calibration = updatedRecord
            self.sceneController.setCalibrationTransform(updatedRecord.transform)
            self.sceneController.renderControlPointPins(updatedRecord.controlPoints)

            if let transform = updatedRecord.transform,
               let rawMesh = try await ModelStudioExporter.loadCurrentRawMesh(project: finalProject, loadedMesh: sceneController.loadedMesh, container: container) {
                let calibratedMesh = rawMesh.applying(transform)
                let bundle = await container.projectStore.projectBundleURL(for: finalProject)
                let relPath = "reconstruction/model_calibrated.ply"
                let outURL = bundle.appendingPathComponent(relPath)
                try container.meshIO.writePLY(calibratedMesh, to: outURL)
                finalProject.calibratedModelRelativePath = relPath
                if let range = calibratedMesh.elevationRange(axis: 2) {
                    finalProject.elevationMin = range.min
                    finalProject.elevationMax = range.max
                    sceneController.updateShaderUniforms(
                        minElev: Float(range.min),
                        maxElev: Float(range.max),
                        interval: contourInterval,
                        showContours: showContours
                    )
                }
                try await container.projectStore.saveProject(finalProject)
            }

            self.project = finalProject
            if let rmse = updatedRecord.transform?.rmseMeters {
                statusMessage = String(format: "配准完成，RMSE = %.2f cm", rmse * 100.0)
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func updateContourSettings() {
        sceneController.updateShaderUniforms(
            minElev: sceneController.minElevation,
            maxElev: sceneController.maxElevation,
            interval: contourInterval,
            showContours: showContours
        )
    }

    public func exportDeliverable(format: ElevationExportFormat) async {
        errorMessage = nil
        do {
            let result = try await ModelStudioExporter.export(
                format: format,
                project: project,
                calibration: calibration,
                contourInterval: contourInterval,
                loadedMesh: sceneController.loadedMesh,
                container: container
            )
            exportedFileURL = result.url
            statusMessage = "已导出：\(result.filename)"
        } catch {
            JianshanLog.storage.error("Export failed (\(format.rawValue, privacy: .public)): \(error.localizedDescription, privacy: .public)")
            errorMessage = error.localizedDescription
        }
    }
}

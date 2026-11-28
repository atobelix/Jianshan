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
        let reconstructedCandidates = [
            project.calibratedModelRelativePath,
            project.rawModelRelativePath
        ].compactMap { $0 }

        for rel in reconstructedCandidates {
            let url = bundle.appendingPathComponent(rel)
            if FileManager.default.fileExists(atPath: url.path) {
                sceneController.loadModel(at: url)
                hasReconstructedMesh = sceneController.hasLoadedModel
                return
            }
        }

        // Only sparse preview cloud exists -> show cloud preview and allow 1-tap reconstruction
        if let previewRel = project.previewCloudRelativePath {
            let url = bundle.appendingPathComponent(previewRel)
            if FileManager.default.fileExists(atPath: url.path) {
                sceneController.loadModel(at: url)
            }
        }
        hasReconstructedMesh = false
    }

    public func setRenderMode(_ mode: TerrainRenderMode) {
        self.renderMode = mode
        sceneController.setRenderMode(mode)
    }

    public func handleCanvasTap(at screenPoint: CGPoint) {
        guard !isReconstructing else { return }
        guard let reading = sceneController.probeElevation(at: screenPoint) else {
            return
        }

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
                        updated.rawModelRelativePath = "reconstruction/\(outputURL.lastPathComponent)"
                        updated.updatedAt = Date()
                        try? await self.container.projectStore.saveProject(updated)
                        self.project = updated
                        self.sceneController.loadModel(at: outputURL)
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

            if let transform = updatedRecord.transform, let rawMesh = try await loadCurrentRawMesh() {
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
            let bundle = await container.projectStore.projectBundleURL(for: project)
            let exportsDir = bundle.appendingPathComponent("exports", isDirectory: true)
            try FileManager.default.createDirectory(at: exportsDir, withIntermediateDirectories: true)
            let filename = "\(project.name)_\(format.rawValue).\(format.fileExtension)"
            let outURL = exportsDir.appendingPathComponent(filename)

            switch format {
            case .las:
                guard let mesh = try await loadBestMeshForExport() else {
                    throw NSError(domain: "Jianshan.Export", code: 404, userInfo: [NSLocalizedDescriptionKey: "未找到可导出的点云或模型文件。"])
                }
                let res = try container.exporters.exportLAS12(points: mesh.vertices, colors: mesh.vertexColors, to: outURL)
                exportedFileURL = res.url
            case .dxf:
                guard let mesh = try await loadBestMeshForExport() else {
                    throw NSError(domain: "Jianshan.Export", code: 404, userInfo: [NSLocalizedDescriptionKey: "未找到可提取等高线的三维网格。"])
                }
                let elevAxis = project.calibratedModelRelativePath != nil ? 2 : 1
                exportedFileURL = try container.exporters.exportDXFContours(
                    from: mesh,
                    interval: Double(contourInterval),
                    elevationAxis: elevAxis,
                    to: outURL
                )
            case .obj:
                guard let mesh = try await loadBestMeshForExport() else {
                    throw NSError(domain: "Jianshan.Export", code: 404, userInfo: [NSLocalizedDescriptionKey: "未找到可导出的三维网格。"])
                }
                exportedFileURL = try container.exporters.exportOBJ(mesh: mesh, to: outURL)
            case .usdz:
                guard let rel = project.rawModelRelativePath, rel.hasSuffix(".usdz") else {
                    throw NSError(domain: "Jianshan.Export", code: 404, userInfo: [NSLocalizedDescriptionKey: "当前项目尚未生成 USDZ 模型。"])
                }
                let srcURL = bundle.appendingPathComponent(rel)
                try? FileManager.default.removeItem(at: outURL)
                try FileManager.default.copyItem(at: srcURL, to: outURL)
                exportedFileURL = outURL
            case .pdfReport:
                exportedFileURL = try container.exporters.exportAccuracyReport(
                    project: project,
                    calibration: calibration,
                    to: outURL
                )
            }
            statusMessage = "已导出：\(filename)"
        } catch {
            JianshanLog.storage.error("Export failed (\(format.rawValue, privacy: .public)): \(error.localizedDescription, privacy: .public)")
            errorMessage = error.localizedDescription
        }
    }

    private func loadCurrentRawMesh() async throws -> TerrainMesh? {
        if let loaded = sceneController.loadedMesh { return loaded }
        let bundle = await container.projectStore.projectBundleURL(for: project)
        for rel in [project.rawModelRelativePath, project.previewCloudRelativePath].compactMap({ $0 }) {
            let url = bundle.appendingPathComponent(rel)
            if url.pathExtension.lowercased() == "ply" { return try container.meshIO.readPLY(from: url) }
            if url.pathExtension.lowercased() == "obj" { return try container.meshIO.readOBJ(from: url) }
        }
        return nil
    }

    private func loadBestMeshForExport() async throws -> TerrainMesh? {
        let bundle = await container.projectStore.projectBundleURL(for: project)
        if let calRel = project.calibratedModelRelativePath {
            let url = bundle.appendingPathComponent(calRel)
            if FileManager.default.fileExists(atPath: url.path) { return try container.meshIO.readPLY(from: url) }
        }
        return try await loadCurrentRawMesh()
    }
}

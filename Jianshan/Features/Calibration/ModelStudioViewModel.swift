import Foundation
import Observation
import simd
import JianshanDomain
import GeodesyEngine
import RenderingEngine
import ProjectStorage

public enum StudioInteractionMode: String, CaseIterable, Identifiable {
    case probe = "高程探针"
    case pickGCP = "表面打点"
    case scaleBar = "标尺定标"

    public var id: String { rawValue }
}

@MainActor
@Observable
public final class ModelStudioViewModel {
    public enum SheetTab: String, CaseIterable, Identifiable {
        case reconstruction = "三维重建"
        case calibration = "控制点 (GCP)"

        public var id: String { rawValue }
    }

    public var project: TerrainProject
    public var selectedTab: SheetTab = .reconstruction
    public var interactionMode: StudioInteractionMode = .probe
    public var selectedQuality: ReconstructionQuality = .standard
    public var reconstructionProgress: ReconstructionProgress?
    public var isReconstructing = false

    public var calibration = CalibrationRecord()
    public var latestProbe: ElevationProbeReading?
    public var latestGNSS: GNSSCoordinate?
    public var pendingNewGCP: ControlPoint?
    public var scaleBarPoints: [[Double]] = []
    public var showingScaleBarPrompt = false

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
            if let transform = calibration.transform {
                sceneController.setCalibrationTransform(transform)
            }
            await loadBestAvailableModel()
            sceneController.renderControlPointPins(calibration.controlPoints)
            startGNSSListener()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func stopListeners() {
        gnssTask?.cancel()
        if let src = activeGNSSSource {
            Task { await src.disconnect() }
        }
    }

    private func startGNSSListener() {
        let src = container.makeGNSSSource()
        self.activeGNSSSource = src
        gnssTask = Task {
            try? await src.connect()
            for await coord in src.coordinateStream {
                self.latestGNSS = coord
            }
        }
    }

    private func loadBestAvailableModel() async {
        let bundle = await container.projectStore.projectBundleURL(for: project)
        let candidates = [
            project.calibratedModelRelativePath,
            project.rawModelRelativePath,
            project.previewCloudRelativePath
        ].compactMap { $0 }

        for rel in candidates {
            let url = bundle.appendingPathComponent(rel)
            if FileManager.default.fileExists(atPath: url.path) {
                sceneController.loadModel(at: url)
                return
            }
        }
    }

    public func handleCanvasTap(at screenPoint: CGPoint) {
        guard let reading = sceneController.probeElevation(at: screenPoint) else {
            statusMessage = "未拾取到地形表面，请点击模型区域。"
            return
        }

        switch interactionMode {
        case .probe:
            latestProbe = reading
        case .pickGCP:
            let nextIdx = calibration.controlPoints.count + 1
            let gcp = ControlPoint(
                label: "GCP-\(nextIdx)",
                localPosition: reading.localPoint,
                source: .manual
            )
            pendingNewGCP = gcp
        case .scaleBar:
            scaleBarPoints.append(reading.localPoint)
            if scaleBarPoints.count == 1 {
                statusMessage = "已选取标尺起点，请点击标尺终点。"
            } else if scaleBarPoints.count >= 2 {
                showingScaleBarPrompt = true
            }
        }
    }

    public func applyKnownScaleBar(distanceMeters: Double) async {
        guard scaleBarPoints.count >= 2 else { return }
        defer { scaleBarPoints.removeAll() }
        do {
            let factor = try umeyama.solveKnownBaselineScale(
                pointA: scaleBarPoints[0],
                pointB: scaleBarPoints[1],
                knownDistanceMeters: distanceMeters
            )
            var updated = project
            updated.accuracyStatus = .relativeScale(scaleUncertaintyPercent: 1.5)
            updated.updatedAt = Date()
            try await container.projectStore.saveProject(updated)
            self.project = updated
            statusMessage = String(format: "已知标尺定标完成，比例尺系数 s = %.4f", factor)
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func autoLevelWithIMUGravity() async {
        do {
            let keyframes = try await container.projectStore.loadKeyframes(for: project)
            guard !keyframes.isEmpty else {
                statusMessage = "未找到采集姿态记录（poses.jsonl）。"
                return
            }
            var sum = SIMD3<Float>(0, 0, 0)
            for kf in keyframes where kf.gravityVector.count == 3 {
                sum += SIMD3<Float>(kf.gravityVector[0], kf.gravityVector[1], kf.gravityVector[2])
            }
            sceneController.alignToGravity(sum / Float(keyframes.count))
            statusMessage = "已按 \(keyframes.count) 帧 IMU 重力均值自动拉平地形。"
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func startReconstruction() {
        guard !isReconstructing else { return }
        isReconstructing = true
        errorMessage = nil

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

            // Apply 7-parameter transform globally to mesh vertices and persist `model_calibrated.ply`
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
                statusMessage = String(format: "配准解算完成，整体 RMSE = %.2f cm", rmse * 100.0)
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
                    throw NSError(domain: "Jianshan.Export", code: 404, userInfo: [NSLocalizedDescriptionKey: "未找到可导出的点云或模型文件，请先完成扫描与重建。"])
                }
                exportedFileURL = try container.exporters.exportLAS12(points: mesh.vertices, to: outURL)
            case .dxf:
                guard let mesh = try await loadBestMeshForExport() else {
                    throw NSError(domain: "Jianshan.Export", code: 404, userInfo: [NSLocalizedDescriptionKey: "未找到可提取等高线的三维网格，请先完成重建。"])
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
                    throw NSError(domain: "Jianshan.Export", code: 404, userInfo: [NSLocalizedDescriptionKey: "当前项目尚未生成 USDZ 模型，请先在真机上执行 Object Capture 重建。"])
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
            statusMessage = "已生成导出文件：\(filename)"
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func loadCurrentRawMesh() async throws -> TerrainMesh? {
        if let loaded = sceneController.loadedMesh { return loaded }
        let bundle = await container.projectStore.projectBundleURL(for: project)
        let candidates = [project.rawModelRelativePath, project.previewCloudRelativePath].compactMap { $0 }
        for rel in candidates {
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
            if FileManager.default.fileExists(atPath: url.path) {
                return try container.meshIO.readPLY(from: url)
            }
        }
        return try await loadCurrentRawMesh()
    }
}

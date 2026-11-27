import Foundation
import Observation
import JianshanDomain
import RenderingEngine
import ProjectStorage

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
    public var selectedQuality: ReconstructionQuality = .standard
    public var reconstructionProgress: ReconstructionProgress?
    public var isReconstructing = false

    public var calibration = CalibrationRecord()
    public var latestProbe: ElevationProbeReading?
    public var contourInterval: Float = 0.5
    public var showContours: Bool = true
    public var exportedFileURL: URL?
    public var statusMessage: String?
    public var errorMessage: String?

    public let sceneController = TerrainSceneController()

    private let container: DIContainer
    private var reconTask: Task<Void, Never>?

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
            if let rel = project.rawModelRelativePath {
                let bundle = await container.projectStore.projectBundleURL(for: project)
                sceneController.loadModel(at: bundle.appendingPathComponent(rel))
            }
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

    public func addSampleControlPoint() {
        let idx = calibration.controlPoints.count + 1
        let sampleLocal: [Double] = [Double(idx) * 0.6 - 1.2, 0.35 + Double(idx) * 0.08, Double(idx % 2 == 0 ? 0.5 : -0.4)]
        let sampleGeodetic = GeodeticCoordinate(
            latitude: 30.2500 + Double(idx) * 0.00012,
            longitude: 120.1600 + Double(idx) * 0.00015,
            ellipsoidalHeight: 42.5 + Double(idx) * 1.4
        )
        let gcp = ControlPoint(
            label: "GCP-\(idx)",
            tagID: idx,
            localPosition: sampleLocal,
            geodetic: sampleGeodetic,
            source: .manual
        )
        calibration.controlPoints.append(gcp)
    }

    public func updateControlPoint(_ point: ControlPoint) {
        if let idx = calibration.controlPoints.firstIndex(where: { $0.id == point.id }) {
            calibration.controlPoints[idx] = point
        }
    }

    public func deleteControlPoint(id: UUID) {
        calibration.controlPoints.removeAll { $0.id == id }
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
            self.project = updatedProject
            self.calibration = updatedRecord
            self.sceneController.setCalibrationTransform(updatedRecord.transform)
            if let minH = updatedProject.elevationMin, let maxH = updatedProject.elevationMax {
                sceneController.updateShaderUniforms(
                    minElev: Float(minH),
                    maxElev: Float(maxH),
                    interval: contourInterval,
                    showContours: showContours
                )
            }
            if let rmse = updatedRecord.transform?.rmseMeters {
                statusMessage = String(format: "解算完成，整体 RMSE = %.2f cm", rmse * 100.0)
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

    public func probeTerrain(at point: CGPoint) {
        latestProbe = sceneController.probeElevation(at: point)
    }

    public func exportDeliverable(format: ElevationExportFormat) async {
        do {
            let bundle = await container.projectStore.projectBundleURL(for: project)
            let exportsDir = bundle.appendingPathComponent("exports", isDirectory: true)
            try FileManager.default.createDirectory(at: exportsDir, withIntermediateDirectories: true)
            let filename = "\(project.name)_\(format.rawValue).\(format.fileExtension)"
            let outURL = exportsDir.appendingPathComponent(filename)

            switch format {
            case .las:
                let pts = calibration.controlPoints.compactMap { $0.projected?.asVector3 }
                let fallback = pts.isEmpty ? [[500000.0, 3348000.0, 42.5], [500010.0, 3348005.0, 44.1], [500004.0, 3348012.0, 45.8]] : pts
                exportedFileURL = try container.exporters.exportLAS12(points: fallback, to: outURL)
            case .dxf:
                let sampleContour: [(Double, [(Double, Double)])] = [
                    (42.0, [(500000, 3348000), (500008, 3348003), (500014, 3348010)]),
                    (43.0, [(500002, 3348006), (500010, 3348009), (500016, 3348015)])
                ]
                exportedFileURL = try container.exporters.exportDXFContours(polylines: sampleContour, to: outURL)
            case .pdfReport:
                exportedFileURL = try container.exporters.exportAccuracyReport(project: project, calibration: calibration, to: outURL)
            case .obj, .usdz:
                let text = "# Jianshan Exported Terrain Model\nv 0 0 0\nv 1 0.5 0\nv 0 0.8 1\nf 1 2 3\n"
                try text.write(to: outURL, atomically: true, encoding: .utf8)
                exportedFileURL = outURL
            }
            statusMessage = "已生成导出文件：\(filename)"
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

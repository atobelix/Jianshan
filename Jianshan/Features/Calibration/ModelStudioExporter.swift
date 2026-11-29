import Foundation
import JianshanDomain
import ProjectStorage

/// Dedicated export helper extracted from `ModelStudioViewModel` to keep ViewModel under 400 lines.
enum ModelStudioExporter {
    static func export(
        format: ElevationExportFormat,
        project: TerrainProject,
        calibration: CalibrationRecord,
        contourInterval: Float,
        loadedMesh: TerrainMesh?,
        container: DIContainer
    ) async throws -> (url: URL, filename: String) {
        let bundle = await container.projectStore.projectBundleURL(for: project)
        let exportsDir = bundle.appendingPathComponent("exports", isDirectory: true)
        try FileManager.default.createDirectory(at: exportsDir, withIntermediateDirectories: true)
        let filename = "\(project.name)_\(format.rawValue).\(format.fileExtension)"
        let outURL = exportsDir.appendingPathComponent(filename)

        switch format {
        case .spz:
            guard let rel = project.splatSPZRelativePath else {
                throw NSError(domain: "Jianshan.Export", code: 404, userInfo: [NSLocalizedDescriptionKey: "当前项目尚未生成 3DGS (.spz) 场景文件。"])
            }
            let srcURL = bundle.appendingPathComponent(rel)
            guard FileManager.default.fileExists(atPath: srcURL.path) else {
                throw NSError(domain: "Jianshan.Export", code: 404, userInfo: [NSLocalizedDescriptionKey: "未找到 3DGS (.spz) 源文件。"])
            }
            try? FileManager.default.removeItem(at: outURL)
            try FileManager.default.copyItem(at: srcURL, to: outURL)
            return (outURL, filename)
        case .ply3dgs:
            guard let rel = project.splatPLYRelativePath else {
                throw NSError(domain: "Jianshan.Export", code: 404, userInfo: [NSLocalizedDescriptionKey: "当前项目尚未生成 3DGS (.ply) 场景文件。"])
            }
            let srcURL = bundle.appendingPathComponent(rel)
            guard FileManager.default.fileExists(atPath: srcURL.path) else {
                throw NSError(domain: "Jianshan.Export", code: 404, userInfo: [NSLocalizedDescriptionKey: "未找到 3DGS (.ply) 源文件。"])
            }
            try? FileManager.default.removeItem(at: outURL)
            try FileManager.default.copyItem(at: srcURL, to: outURL)
            return (outURL, filename)
        case .las:
            guard let mesh = try await loadBestMesh(project: project, loadedMesh: loadedMesh, container: container) else {
                throw NSError(domain: "Jianshan.Export", code: 404, userInfo: [NSLocalizedDescriptionKey: "未找到可导出的点云或模型文件。"])
            }
            let res = try container.exporters.exportLAS12(points: mesh.vertices, colors: mesh.vertexColors, to: outURL)
            return (res.url, filename)
        case .dxf:
            guard let mesh = try await loadBestMesh(project: project, loadedMesh: loadedMesh, container: container) else {
                throw NSError(domain: "Jianshan.Export", code: 404, userInfo: [NSLocalizedDescriptionKey: "未找到可提取等高线的三维网格。"])
            }
            let elevAxis = project.calibratedModelRelativePath != nil ? 2 : 1
            let url = try container.exporters.exportDXFContours(from: mesh, interval: Double(contourInterval), elevationAxis: elevAxis, to: outURL)
            return (url, filename)
        case .obj:
            guard let mesh = try await loadBestMesh(project: project, loadedMesh: loadedMesh, container: container) else {
                throw NSError(domain: "Jianshan.Export", code: 404, userInfo: [NSLocalizedDescriptionKey: "未找到可导出的三维网格。"])
            }
            let url = try container.exporters.exportOBJ(mesh: mesh, to: outURL)
            return (url, filename)
        case .usdz:
            guard let rel = project.rawModelRelativePath, rel.hasSuffix(".usdz") else {
                throw NSError(domain: "Jianshan.Export", code: 404, userInfo: [NSLocalizedDescriptionKey: "当前项目尚未生成 USDZ 模型。"])
            }
            let srcURL = bundle.appendingPathComponent(rel)
            try? FileManager.default.removeItem(at: outURL)
            try FileManager.default.copyItem(at: srcURL, to: outURL)
            return (outURL, filename)
        case .pdfReport:
            let url = try container.exporters.exportAccuracyReport(project: project, calibration: calibration, to: outURL)
            return (url, filename)
        }
    }

    static func loadCurrentRawMesh(
        project: TerrainProject,
        loadedMesh: TerrainMesh?,
        container: DIContainer
    ) async throws -> TerrainMesh? {
        if let loadedMesh { return loadedMesh }
        let bundle = await container.projectStore.projectBundleURL(for: project)
        for rel in [project.rawModelRelativePath, project.previewCloudRelativePath].compactMap({ $0 }) {
            let url = bundle.appendingPathComponent(rel)
            if url.pathExtension.lowercased() == "ply" { return try container.meshIO.readPLY(from: url) }
            if url.pathExtension.lowercased() == "obj" { return try container.meshIO.readOBJ(from: url) }
        }
        return nil
    }

    static func loadBestMesh(
        project: TerrainProject,
        loadedMesh: TerrainMesh?,
        container: DIContainer
    ) async throws -> TerrainMesh? {
        let bundle = await container.projectStore.projectBundleURL(for: project)
        if let calRel = project.calibratedModelRelativePath {
            let url = bundle.appendingPathComponent(calRel)
            if FileManager.default.fileExists(atPath: url.path) { return try container.meshIO.readPLY(from: url) }
        }
        return try await loadCurrentRawMesh(project: project, loadedMesh: loadedMesh, container: container)
    }
}

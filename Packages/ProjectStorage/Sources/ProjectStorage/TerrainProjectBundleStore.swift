import Foundation
import JianshanDomain

/// Actor-isolated Document Bundle store managing `.terrainproj` directories:
/// ```
/// <Project>.terrainproj/
/// ├── manifest.json
/// ├── calibration.json
/// ├── raw_capture/
/// │   ├── frames/
/// │   └── poses.jsonl
/// ├── reconstruction/
/// └── exports/
/// ```
public actor TerrainProjectBundleStore: ProjectStore {
    private let rootDirectory: URL
    private let encoder: JSONEncoder
    private let decoder: JSONDecoder

    public init(rootDirectory: URL? = nil) {
        if let rootDirectory {
            self.rootDirectory = rootDirectory
        } else {
            let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
                ?? URL(fileURLWithPath: NSTemporaryDirectory())
            self.rootDirectory = docs.appendingPathComponent("JianshanProjects", isDirectory: true)
        }
        self.encoder = JSONEncoder()
        self.encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        self.encoder.dateEncodingStrategy = .iso8601

        self.decoder = JSONDecoder()
        self.decoder.dateDecodingStrategy = .iso8601
    }

    private func ensureRootExists() throws {
        try FileManager.default.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
    }

    public func projectBundleURL(for project: TerrainProject) -> URL {
        rootDirectory.appendingPathComponent(project.bundleFolderName, isDirectory: true)
    }

    public func framesDirectoryURL(for project: TerrainProject) -> URL {
        projectBundleURL(for: project)
            .appendingPathComponent("raw_capture", isDirectory: true)
            .appendingPathComponent("frames", isDirectory: true)
    }

    public func listProjects() async throws -> [TerrainProject] {
        try ensureRootExists()
        let contents = try FileManager.default.contentsOfDirectory(
            at: rootDirectory,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        )
        var projects: [TerrainProject] = []
        for url in contents where url.pathExtension == "terrainproj" {
            let manifestURL = url.appendingPathComponent("manifest.json")
            guard let data = try? Data(contentsOf: manifestURL),
                  var project = try? decoder.decode(TerrainProject.self, from: data) else {
                continue
            }
            project.rawCacheBytes = directorySizeBytes(
                at: url.appendingPathComponent("raw_capture", isDirectory: true)
            )
            projects.append(project)
        }
        return projects.sorted { $0.updatedAt > $1.updatedAt }
    }

    public func createProject(name: String, crs: CoordinateReferenceSystem) async throws -> TerrainProject {
        try ensureRootExists()
        let project = TerrainProject(name: name, crs: crs)
        let bundleURL = projectBundleURL(for: project)
        let dirs = [
            bundleURL,
            bundleURL.appendingPathComponent("raw_capture/frames", isDirectory: true),
            bundleURL.appendingPathComponent("reconstruction", isDirectory: true),
            bundleURL.appendingPathComponent("exports", isDirectory: true)
        ]
        for dir in dirs {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        try await saveProject(project)
        try await saveCalibration(CalibrationRecord(crs: crs), for: project)
        return project
    }

    public func loadProject(id: UUID) async throws -> TerrainProject {
        let all = try await listProjects()
        guard let found = all.first(where: { $0.id == id }) else {
            throw NSError(domain: "Jianshan.Storage", code: 404, userInfo: [NSLocalizedDescriptionKey: "未找到项目"])
        }
        return found
    }

    public func saveProject(_ project: TerrainProject) async throws {
        let bundleURL = projectBundleURL(for: project)
        try FileManager.default.createDirectory(at: bundleURL, withIntermediateDirectories: true)
        let manifestURL = bundleURL.appendingPathComponent("manifest.json")
        let data = try encoder.encode(project)
        try data.write(to: manifestURL, options: .atomic)
    }

    public func deleteProject(id: UUID) async throws {
        let project = try await loadProject(id: id)
        let bundleURL = projectBundleURL(for: project)
        if FileManager.default.fileExists(atPath: bundleURL.path) {
            try FileManager.default.removeItem(at: bundleURL)
        }
    }

    public func appendKeyframe(_ meta: KeyframeMeta, imageData: Data, to project: TerrainProject) async throws -> TerrainProject {
        let framesDir = framesDirectoryURL(for: project)
        try FileManager.default.createDirectory(at: framesDir, withIntermediateDirectories: true)

        let imageURL = framesDir.appendingPathComponent(meta.imageFilename)
        try imageData.write(to: imageURL, options: .atomic)

        let posesURL = projectBundleURL(for: project)
            .appendingPathComponent("raw_capture/poses.jsonl")
        let lineEncoder = JSONEncoder()
        lineEncoder.dateEncodingStrategy = .iso8601
        var lineData = try lineEncoder.encode(meta)
        lineData.append(0x0A) // newline

        if FileManager.default.fileExists(atPath: posesURL.path) {
            let handle = try FileHandle(forWritingTo: posesURL)
            defer { try? handle.close() }
            try handle.seekToEnd()
            try handle.write(contentsOf: lineData)
        } else {
            try lineData.write(to: posesURL, options: .atomic)
        }

        var updated = project
        updated.frameCount += 1
        updated.updatedAt = Date()
        updated.rawCacheBytes += Int64(imageData.count + lineData.count)
        try await saveProject(updated)
        return updated
    }

    public func loadKeyframes(for project: TerrainProject) async throws -> [KeyframeMeta] {
        let posesURL = projectBundleURL(for: project)
            .appendingPathComponent("raw_capture/poses.jsonl")
        guard FileManager.default.fileExists(atPath: posesURL.path) else { return [] }
        let content = try String(contentsOf: posesURL, encoding: .utf8)
        return content
            .components(separatedBy: .newlines)
            .filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
            .compactMap { line in
                guard let data = line.data(using: .utf8) else { return nil }
                return try? decoder.decode(KeyframeMeta.self, from: data)
            }
    }

    public func loadCalibration(for project: TerrainProject) async throws -> CalibrationRecord {
        let url = projectBundleURL(for: project).appendingPathComponent("calibration.json")
        guard let data = try? Data(contentsOf: url) else {
            return CalibrationRecord(crs: project.crs)
        }
        return try decoder.decode(CalibrationRecord.self, from: data)
    }

    public func saveCalibration(_ record: CalibrationRecord, for project: TerrainProject) async throws {
        let url = projectBundleURL(for: project).appendingPathComponent("calibration.json")
        let data = try encoder.encode(record)
        try data.write(to: url, options: .atomic)
    }

    public func clearRawCaptureCache(for project: TerrainProject) async throws -> TerrainProject {
        let rawDir = projectBundleURL(for: project).appendingPathComponent("raw_capture", isDirectory: true)
        if FileManager.default.fileExists(atPath: rawDir.path) {
            try FileManager.default.removeItem(at: rawDir)
            try FileManager.default.createDirectory(
                at: rawDir.appendingPathComponent("frames", isDirectory: true),
                withIntermediateDirectories: true
            )
        }
        var updated = project
        updated.rawCacheBytes = 0
        updated.updatedAt = Date()
        try await saveProject(updated)
        return updated
    }

    private func directorySizeBytes(at url: URL) -> Int64 {
        guard let enumerator = FileManager.default.enumerator(
            at: url,
            includingPropertiesForKeys: [.fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }
        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            let size = (try? fileURL.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            total += Int64(size)
        }
        return total
    }
}

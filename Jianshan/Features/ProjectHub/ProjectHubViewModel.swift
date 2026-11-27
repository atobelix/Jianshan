import Foundation
import SwiftData
import Observation
import JianshanDomain
import ProjectStorage

@MainActor
@Observable
public final class ProjectHubViewModel {
    public var projects: [TerrainProject] = []
    public var thumbnailPaths: [UUID: URL] = [:]
    public var isLoading = false
    public var errorMessage: String?

    private let projectStore: any ProjectStore
    private let synchronizer: ProjectIndexSynchronizer

    public init(projectStore: any ProjectStore, synchronizer: ProjectIndexSynchronizer) {
        self.projectStore = projectStore
        self.synchronizer = synchronizer
    }

    public func loadProjects(modelContext: ModelContext? = nil) async {
        isLoading = true
        defer { isLoading = false }
        do {
            let loaded = try await projectStore.listProjects()
            self.projects = loaded
            if let modelContext {
                synchronizer.sync(projects: loaded, into: modelContext)
            }
            var thumbs: [UUID: URL] = [:]
            for p in loaded {
                if let rel = p.thumbnailRelativePath {
                    let url = await projectStore.projectBundleURL(for: p).appendingPathComponent(rel)
                    if FileManager.default.fileExists(atPath: url.path) {
                        thumbs[p.id] = url
                    }
                }
            }
            self.thumbnailPaths = thumbs
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func createNewProject(
        name: String,
        crs: CoordinateReferenceSystem,
        modelContext: ModelContext? = nil
    ) async -> TerrainProject? {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let title = trimmed.isEmpty ? defaultProjectTitle() : trimmed
        do {
            let project = try await projectStore.createProject(name: title, crs: crs)
            projects.insert(project, at: 0)
            if let modelContext {
                synchronizer.sync(projects: projects, into: modelContext)
            }
            return project
        } catch {
            errorMessage = error.localizedDescription
            return nil
        }
    }

    public func clearCache(for project: TerrainProject) async {
        do {
            let updated = try await projectStore.clearRawCaptureCache(for: project)
            if let idx = projects.firstIndex(where: { $0.id == updated.id }) {
                projects[idx] = updated
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func deleteProject(_ project: TerrainProject, modelContext: ModelContext? = nil) async {
        do {
            try await projectStore.deleteProject(id: project.id)
            projects.removeAll { $0.id == project.id }
            thumbnailPaths.removeValue(forKey: project.id)
            if let modelContext {
                synchronizer.sync(projects: projects, into: modelContext)
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func defaultProjectTitle() -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "MMdd_HHmm"
        return "边坡踏勘_\(formatter.string(from: Date()))"
    }
}

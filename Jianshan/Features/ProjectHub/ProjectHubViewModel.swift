import Foundation
import Observation
import JianshanDomain

@MainActor
@Observable
public final class ProjectHubViewModel {
    public var projects: [TerrainProject] = []
    public var isLoading = false
    public var errorMessage: String?

    private let projectStore: any ProjectStore
    private let defaultCRS: CoordinateReferenceSystem

    public init(projectStore: any ProjectStore, defaultCRS: CoordinateReferenceSystem) {
        self.projectStore = projectStore
        self.defaultCRS = defaultCRS
    }

    public func loadProjects() async {
        isLoading = true
        defer { isLoading = false }
        do {
            projects = try await projectStore.listProjects()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func createNewProject(name: String) async -> TerrainProject? {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let title = trimmed.isEmpty ? defaultProjectTitle() : trimmed
        do {
            let project = try await projectStore.createProject(name: title, crs: defaultCRS)
            projects.insert(project, at: 0)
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

    public func deleteProject(_ project: TerrainProject) async {
        do {
            try await projectStore.deleteProject(id: project.id)
            projects.removeAll { $0.id == project.id }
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

import Foundation
import SwiftData
import JianshanDomain

/// Lightweight SwiftData index mirroring `.terrainproj` bundles for instant Project Hub rendering.
@Model
public final class TerrainProjectIndex {
    @Attribute(.unique) public var projectID: UUID
    public var name: String
    public var bundleFolderName: String
    public var createdAt: Date
    public var updatedAt: Date
    public var frameCount: Int
    public var accuracyBadge: String

    public init(from project: TerrainProject) {
        self.projectID = project.id
        self.name = project.name
        self.bundleFolderName = project.bundleFolderName
        self.createdAt = project.createdAt
        self.updatedAt = project.updatedAt
        self.frameCount = project.frameCount
        self.accuracyBadge = project.accuracyStatus.badgeText
    }

    public func update(from project: TerrainProject) {
        self.name = project.name
        self.bundleFolderName = project.bundleFolderName
        self.updatedAt = project.updatedAt
        self.frameCount = project.frameCount
        self.accuracyBadge = project.accuracyStatus.badgeText
    }
}

/// Keeps SwiftData `TerrainProjectIndex` strictly synchronized with the `.terrainproj` bundle store.
@MainActor
public struct ProjectIndexSynchronizer {
    public init() {}

    public func sync(projects: [TerrainProject], into context: ModelContext) {
        let existing = (try? context.fetch(FetchDescriptor<TerrainProjectIndex>())) ?? []
        let byID = Dictionary(uniqueKeysWithValues: existing.map { ($0.projectID, $0) })
        let activeIDs = Set(projects.map(\.id))

        for project in projects {
            if let entry = byID[project.id] {
                entry.update(from: project)
            } else {
                context.insert(TerrainProjectIndex(from: project))
            }
        }
        for entry in existing where !activeIDs.contains(entry.projectID) {
            context.delete(entry)
        }
        try? context.save()
    }
}

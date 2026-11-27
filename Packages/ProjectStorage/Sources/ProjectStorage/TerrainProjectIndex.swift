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
}

import Foundation
import CoreVideo
import CoreImage
import simd
import JianshanDomain

/// Actor-isolated incremental disk writer keeping peak capture memory under ~150MB,
/// saving real keyframe images, thumbnail JPEG, and sparse preview PLY cloud.
public actor DiskWriterActor {
    private let projectStore: any ProjectStore
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private var nextIndex: Int = 1

    public init(projectStore: any ProjectStore, startingIndex: Int = 1) {
        self.projectStore = projectStore
        self.nextIndex = max(1, startingIndex)
    }

    public func writeKeyframe(
        pixelBuffer: CVPixelBuffer,
        cameraTransform: [Float],
        intrinsics: [Float],
        gravityVector: [Float],
        sharpnessScore: Double,
        angularVelocity: Double,
        estimatedOverlap: Double,
        focusLensPosition: Float,
        to project: TerrainProject
    ) async throws -> (TerrainProject, KeyframeMeta) {
        let index = nextIndex
        nextIndex += 1

        let filename = String(format: "%04d.heic", index)
        let imageData = try encodeHEICOrJPEG(pixelBuffer: pixelBuffer)

        let meta = KeyframeMeta(
            index: index,
            timestamp: Date(),
            imageFilename: filename,
            cameraTransform: cameraTransform,
            intrinsics: intrinsics,
            gravityVector: gravityVector,
            sharpnessScore: sharpnessScore,
            angularVelocityRadPerSec: angularVelocity,
            estimatedOverlap: estimatedOverlap,
            focusLensPosition: focusLensPosition
        )

        var updatedProject = try await projectStore.appendKeyframe(meta, imageData: imageData, to: project)

        // Generate a real project thumbnail on the first captured keyframe if absent
        if updatedProject.thumbnailRelativePath == nil,
           let thumbData = encodeThumbnailJPEG(pixelBuffer: pixelBuffer) {
            let bundleURL = await projectStore.projectBundleURL(for: updatedProject)
            let thumbRel = "thumbnail.jpg"
            let thumbURL = bundleURL.appendingPathComponent(thumbRel)
            try? thumbData.write(to: thumbURL, options: .atomic)
            updatedProject.thumbnailRelativePath = thumbRel
            try? await projectStore.saveProject(updatedProject)
        }

        return (updatedProject, meta)
    }

    /// Persists the voxel-downsampled ARKit sparse feature cloud to `reconstruction/preview_cloud.ply`.
    public func writePreviewPointCloud(
        _ points: [SIMD3<Float>],
        to project: TerrainProject
    ) async throws -> TerrainProject {
        guard !points.isEmpty else { return project }
        let bundleURL = await projectStore.projectBundleURL(for: project)
        let reconDir = bundleURL.appendingPathComponent("reconstruction", isDirectory: true)
        try FileManager.default.createDirectory(at: reconDir, withIntermediateDirectories: true)

        let relPath = "reconstruction/preview_cloud.ply"
        let plyURL = bundleURL.appendingPathComponent(relPath)

        var lines: [String] = [
            "ply",
            "format ascii 1.0",
            "element vertex \(points.count)",
            "property float x",
            "property float y",
            "property float z",
            "end_header"
        ]
        lines.reserveCapacity(points.count + 7)
        for p in points {
            lines.append(String(format: "%.5f %.5f %.5f", p.x, p.y, p.z))
        }
        try (lines.joined(separator: "\n") + "\n").write(to: plyURL, atomically: true, encoding: .utf8)

        var updated = project
        updated.previewCloudRelativePath = relPath
        updated.updatedAt = Date()
        try await projectStore.saveProject(updated)
        return updated
    }

    private func encodeHEICOrJPEG(pixelBuffer: CVPixelBuffer) throws -> Data {
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let colorSpace = CGColorSpaceCreateDeviceRGB()

        if let heicData = ciContext.heifRepresentation(
            of: ciImage,
            format: .RGBA8,
            colorSpace: colorSpace,
            options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.90]
        ) {
            return heicData
        }

        if let jpegData = ciContext.jpegRepresentation(
            of: ciImage,
            colorSpace: colorSpace,
            options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.92]
        ) {
            return jpegData
        }

        throw NSError(domain: "Jianshan.Capture", code: 500, userInfo: [NSLocalizedDescriptionKey: "图像帧编码失败"])
    }

    private func encodeThumbnailJPEG(pixelBuffer: CVPixelBuffer) -> Data? {
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let scale = min(1.0, 480.0 / max(ciImage.extent.width, 1.0))
        let resized = ciImage.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        return ciContext.jpegRepresentation(
            of: resized,
            colorSpace: CGColorSpaceCreateDeviceRGB(),
            options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.78]
        )
    }
}

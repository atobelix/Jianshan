import Foundation
import CoreVideo
import CoreImage
import simd
import JianshanDomain

/// Actor-isolated incremental disk writer saving keyframes, thumbnail JPEG,
/// and cross-validated RGB sparse point cloud (`preview_cloud.ply`).
public actor DiskWriterActor {
    private let projectStore: any ProjectStore
    private static let sharedCIContext = CIContext(options: [.useSoftwareRenderer: false])
    private var nextIndex: Int = 1

    public init(projectStore: any ProjectStore, startingIndex: Int = 1) {
        self.projectStore = projectStore
        self.nextIndex = max(1, startingIndex)
    }

    /// Synchronously compresses a `CVPixelBuffer` to HEIC/JPEG `Data` (and optional thumbnail JPEG)
    /// so the caller can release the ARKit `CVPixelBuffer` immediately before asynchronous disk I/O.
    public static func encodeFrameData(
        pixelBuffer: CVPixelBuffer,
        needsThumbnail: Bool
    ) throws -> (imageData: Data, thumbnailData: Data?) {
        try autoreleasepool {
            let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
            let colorSpace = CGColorSpaceCreateDeviceRGB()
            let imageData: Data
            if let heicData = sharedCIContext.heifRepresentation(
                of: ciImage,
                format: .RGBA8,
                colorSpace: colorSpace,
                options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.90]
            ) {
                imageData = heicData
            } else if let jpegData = sharedCIContext.jpegRepresentation(
                of: ciImage,
                colorSpace: colorSpace,
                options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.92]
            ) {
                imageData = jpegData
            } else {
                throw NSError(domain: "Jianshan.Capture", code: 500, userInfo: [NSLocalizedDescriptionKey: "图像帧编码失败"])
            }

            var thumbData: Data?
            if needsThumbnail {
                let scale = min(1.0, 480.0 / max(ciImage.extent.width, 1.0))
                let resized = ciImage.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
                thumbData = sharedCIContext.jpegRepresentation(
                    of: resized,
                    colorSpace: colorSpace,
                    options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.78]
                )
            }
            return (imageData, thumbData)
        }
    }

    public func writeEncodedKeyframe(
        imageData: Data,
        thumbnailData: Data?,
        cameraTransform: [Float],
        intrinsics: [Float],
        gravityVector: [Float],
        sharpnessScore: Double,
        angularVelocity: Double,
        estimatedOverlap: Double,
        focusLensPosition: Float,
        exposureDuration: Double? = nil,
        exposureOffset: Float? = nil,
        captureOrientationCode: Int? = nil,
        depthCacheData: Data? = nil,
        to project: TerrainProject
    ) async throws -> (TerrainProject, KeyframeMeta) {
        let index = nextIndex
        nextIndex += 1

        let filename = String(format: "%04d.heic", index)
        var depthRel: String?
        if let depthCacheData {
            let bundleURL = await projectStore.projectBundleURL(for: project)
            let depthsDir = bundleURL.appendingPathComponent("raw_capture/depths", isDirectory: true)
            try? FileManager.default.createDirectory(at: depthsDir, withIntermediateDirectories: true)
            let dName = String(format: "%04d_disp.f16", index)
            let dURL = depthsDir.appendingPathComponent(dName)
            if (try? depthCacheData.write(to: dURL, options: .atomic)) != nil {
                depthRel = dName
            }
        }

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
            focusLensPosition: focusLensPosition,
            schemaVersion: 2,
            exposureDuration: exposureDuration,
            exposureOffset: exposureOffset,
            depthCacheFilename: depthRel,
            captureOrientationCode: captureOrientationCode
        )

        var updatedProject = try await projectStore.appendKeyframe(meta, imageData: imageData, to: project)

        if updatedProject.thumbnailRelativePath == nil, let thumbData = thumbnailData {
            let bundleURL = await projectStore.projectBundleURL(for: updatedProject)
            let thumbRel = "thumbnail.jpg"
            let thumbURL = bundleURL.appendingPathComponent(thumbRel)
            do {
                try thumbData.write(to: thumbURL, options: .atomic)
                updatedProject.thumbnailRelativePath = thumbRel
                try await projectStore.saveProject(updatedProject)
            } catch {
                JianshanLog.storage.error("Failed to write project thumbnail: \(error.localizedDescription, privacy: .public)")
            }
        }

        return (updatedProject, meta)
    }

    /// Persists the multi-view cross-validated RGB point cloud to `reconstruction/preview_cloud.ply`.
    public func writeVerifiedRGBCloud(
        _ points: [VerifiedColoredPoint],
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
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "end_header"
        ]
        lines.reserveCapacity(points.count + 10)
        for pt in points {
            lines.append(String(
                format: "%.5f %.5f %.5f %u %u %u",
                pt.position.x, pt.position.y, pt.position.z,
                pt.color.x, pt.color.y, pt.color.z
            ))
        }
        try (lines.joined(separator: "\n") + "\n").write(to: plyURL, atomically: true, encoding: .utf8)

        var updated = project
        updated.previewCloudRelativePath = relPath
        updated.updatedAt = Date()
        try await projectStore.saveProject(updated)
        return updated
    }
}

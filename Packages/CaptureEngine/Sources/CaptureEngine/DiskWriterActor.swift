import Foundation
import CoreVideo
import CoreImage
import ImageIO
import UniformTypeIdentifiers
import JianshanDomain

/// Actor-isolated incremental disk writer keeping peak capture memory under ~150MB
/// and guaranteeing crash-safe resume from the last written frame.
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

        let updatedProject = try await projectStore.appendKeyframe(meta, imageData: imageData, to: project)
        return (updatedProject, meta)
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
}

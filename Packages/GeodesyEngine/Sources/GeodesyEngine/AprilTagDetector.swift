import Foundation
import CoreVideo

/// Detected fiducial marker (AprilTag 36h11 / ArUco) in image coordinates.
public struct DetectedFiducialTarget: Identifiable, Sendable, Equatable {
    public let id: Int
    public let centerNormalized: [Double]
    public let confidence: Float

    public init(id: Int, centerNormalized: [Double], confidence: Float) {
        self.id = id
        self.centerNormalized = centerNormalized
        self.confidence = confidence
    }
}

/// Protocol for fiducial target detection (allows plugging OpenCV ArUco/AprilTag C++ xcframework).
public protocol FiducialTargetDetector: Sendable {
    func detectTargets(in pixelBuffer: CVPixelBuffer) async -> [DetectedFiducialTarget]
}

/// Default lightweight stub detector when OpenCV2.xcframework is not yet linked.
public struct DefaultFiducialDetector: FiducialTargetDetector {
    public init() {}

    public func detectTargets(in pixelBuffer: CVPixelBuffer) async -> [DetectedFiducialTarget] {
        // Ready for OpenCV cv::aruco::ArucoDetector (DICT_APRILTAG_36h11) C++ interop bridge.
        return []
    }
}

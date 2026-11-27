import Foundation

/// Umeyama 7-parameter 3D similarity transformation: q = s * R * p + t.
public struct Transform7P: Codable, Sendable, Equatable {
    public let scale: Double
    /// Row-major 3x3 orthogonal rotation matrix R in SO(3) (det(R) = +1).
    public let rotation: [[Double]]
    /// 3-element translation vector t = [tx, ty, tz].
    public let translation: [Double]
    public let rmseMeters: Double
    public let perPointResiduals: [UUID: Double]
    public let computedAt: Date

    public init(
        scale: Double,
        rotation: [[Double]],
        translation: [Double],
        rmseMeters: Double,
        perPointResiduals: [UUID: Double],
        computedAt: Date = Date()
    ) {
        self.scale = scale
        self.rotation = rotation
        self.translation = translation
        self.rmseMeters = rmseMeters
        self.perPointResiduals = perPointResiduals
        self.computedAt = computedAt
    }

    /// Applies q = s * R * p + t to a 3D point in local model space.
    public func apply(to point: [Double]) -> [Double] {
        guard point.count == 3, rotation.count == 3, translation.count == 3 else {
            return point
        }
        let rx = rotation[0][0] * point[0] + rotation[0][1] * point[1] + rotation[0][2] * point[2]
        let ry = rotation[1][0] * point[0] + rotation[1][1] * point[1] + rotation[1][2] * point[2]
        let rz = rotation[2][0] * point[0] + rotation[2][1] * point[1] + rotation[2][2] * point[2]
        return [
            scale * rx + translation[0],
            scale * ry + translation[1],
            scale * rz + translation[2]
        ]
    }

    /// Returns a 4x4 row-major homogeneous transformation matrix.
    public var homogeneousMatrixRowMajor: [[Double]] {
        [
            [scale * rotation[0][0], scale * rotation[0][1], scale * rotation[0][2], translation[0]],
            [scale * rotation[1][0], scale * rotation[1][1], scale * rotation[1][2], translation[1]],
            [scale * rotation[2][0], scale * rotation[2][1], scale * rotation[2][2], translation[2]],
            [0.0, 0.0, 0.0, 1.0]
        ]
    }
}

public struct CalibrationRecord: Codable, Sendable, Equatable {
    public var controlPoints: [ControlPoint]
    public var transform: Transform7P?
    public var crs: CoordinateReferenceSystem
    public var updatedAt: Date

    public init(
        controlPoints: [ControlPoint] = [],
        transform: Transform7P? = nil,
        crs: CoordinateReferenceSystem = .cgcs2000GaussKruger3(zone: 39),
        updatedAt: Date = Date()
    ) {
        self.controlPoints = controlPoints
        self.transform = transform
        self.crs = crs
        self.updatedAt = updatedAt
    }
}

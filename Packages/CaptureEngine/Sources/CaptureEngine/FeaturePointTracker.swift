import Foundation
import CoreVideo
import simd

/// Multi-view cross-validated 3D feature point with running Welford position statistics and RGB color.
public struct VerifiedColoredPoint: Sendable, Equatable {
    public let position: SIMD3<Float>
    public let color: SIMD3<UInt8>
    public let observations: Int

    public init(position: SIMD3<Float>, color: SIMD3<UInt8>, observations: Int) {
        self.position = position
        self.color = color
        self.observations = observations
    }
}

/// Online tracker keyed by ARKit `rawFeaturePoints.identifiers` (`UInt64`).
/// Continuously refines each 3D point's position across frames using Welford running mean & variance,
/// rejects single-frame depth spikes (`observations < minObservations` or `stdDev > maxStdDevMeters`),
/// and samples real RGB color from the camera's YCbCr pixel buffer.
public final class FeaturePointTracker: @unchecked Sendable {
    private struct TrackState {
        var count: Int
        var mean: SIMD3<Float>
        var m2: Float // Sum of squared distances from running mean
        var colorSum: SIMD3<Float>
        var colorCount: Int
    }

    private var tracks: [UInt64: TrackState] = [:]
    private let minObservations: Int
    private let maxStdDevMeters: Float
    private let maxCameraDistanceMeters: Float

    public init(
        minObservations: Int = 3,
        maxStdDevMeters: Float = 0.06,
        maxCameraDistanceMeters: Float = 12.0
    ) {
        self.minObservations = minObservations
        self.maxStdDevMeters = maxStdDevMeters
        self.maxCameraDistanceMeters = maxCameraDistanceMeters
    }

    public func reset() {
        tracks.removeAll(keepingCapacity: false)
    }

    /// Updates tracked feature points with a new ARFrame's points, identifiers, camera pose, and pixel buffer.
    public func ingest(
        points: [SIMD3<Float>],
        identifiers: [UInt64],
        cameraTransform: simd_float4x4,
        intrinsics: simd_float3x3,
        pixelBuffer: CVPixelBuffer?
    ) {
        let count = min(points.count, identifiers.count)
        guard count > 0 else { return }

        let camPos = SIMD3<Float>(cameraTransform.columns.3.x, cameraTransform.columns.3.y, cameraTransform.columns.3.z)
        let worldToCam = cameraTransform.inverse

        var yBase: UnsafePointer<UInt8>?
        var cbcrBase: UnsafePointer<UInt8>?
        var yWidth = 0, yHeight = 0, yRowBytes = 0
        var cbcrWidth = 0, cbcrHeight = 0, cbcrRowBytes = 0

        if let buffer = pixelBuffer, CVPixelBufferGetPlaneCount(buffer) >= 2 {
            CVPixelBufferLockBaseAddress(buffer, .readOnly)
            yWidth = CVPixelBufferGetWidthOfPlane(buffer, 0)
            yHeight = CVPixelBufferGetHeightOfPlane(buffer, 0)
            yRowBytes = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
            if let rawY = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) {
                yBase = UnsafePointer(rawY.assumingMemoryBound(to: UInt8.self))
            }

            cbcrWidth = CVPixelBufferGetWidthOfPlane(buffer, 1)
            cbcrHeight = CVPixelBufferGetHeightOfPlane(buffer, 1)
            cbcrRowBytes = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
            if let rawCbCr = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) {
                cbcrBase = UnsafePointer(rawCbCr.assumingMemoryBound(to: UInt8.self))
            }
        }
        defer {
            if let buffer = pixelBuffer, yBase != nil {
                CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
            }
        }

        for i in 0..<count {
            let pt = points[i]
            let dist = simd_distance(pt, camPos)
            guard dist > 0.15 && dist < maxCameraDistanceMeters else { continue }

            let id = identifiers[i]
            let sampledRGB: SIMD3<Float>? = sampleRGB(
                worldPoint: pt,
                worldToCam: worldToCam,
                intrinsics: intrinsics,
                yBase: yBase, yWidth: yWidth, yHeight: yHeight, yRowBytes: yRowBytes,
                cbcrBase: cbcrBase, cbcrWidth: cbcrWidth, cbcrHeight: cbcrHeight, cbcrRowBytes: cbcrRowBytes
            )

            if var state = tracks[id] {
                // Reject sudden gross ARKit relocalization jump (> 0.35m from established mean)
                if state.count >= 2 && simd_distance(pt, state.mean) > 0.35 {
                    continue
                }
                state.count += 1
                let delta = pt - state.mean
                state.mean += delta / Float(state.count)
                let delta2 = pt - state.mean
                state.m2 += simd_dot(delta, delta2)
                if let rgb = sampledRGB {
                    state.colorSum += rgb
                    state.colorCount += 1
                }
                tracks[id] = state
            } else {
                tracks[id] = TrackState(
                    count: 1,
                    mean: pt,
                    m2: 0.0,
                    colorSum: sampledRGB ?? .zero,
                    colorCount: sampledRGB != nil ? 1 : 0
                )
            }
        }
    }

    /// Returns only cross-validated points (observed >= `minObservations` with converged positional variance).
    public func verifiedPoints() -> [VerifiedColoredPoint] {
        var result: [VerifiedColoredPoint] = []
        result.reserveCapacity(tracks.count / 2)

        for state in tracks.values {
            guard state.count >= minObservations else { continue }
            let variance = state.m2 / Float(max(1, state.count - 1))
            let stdDev = sqrt(max(0, variance))
            guard stdDev <= maxStdDevMeters else { continue }

            let rgb: SIMD3<UInt8>
            if state.colorCount > 0 {
                let avg = state.colorSum / Float(state.colorCount)
                rgb = SIMD3<UInt8>(
                    UInt8(clamping: Int(avg.x.rounded())),
                    UInt8(clamping: Int(avg.y.rounded())),
                    UInt8(clamping: Int(avg.z.rounded()))
                )
            } else {
                rgb = SIMD3<UInt8>(148, 152, 146)
            }
            result.append(VerifiedColoredPoint(position: state.mean, color: rgb, observations: state.count))
        }
        return result
    }

    /// Estimates horizontal covered area in square meters using 25cm x 25cm spatial cells.
    public func estimatedCoverageAreaSqMeters() -> Double {
        struct Cell: Hashable { let x: Int32; let z: Int32 }
        var cells: Set<Cell> = []
        let cellSize: Float = 0.25
        for state in tracks.values where state.count >= minObservations {
            cells.insert(Cell(
                x: Int32(floor(state.mean.x / cellSize)),
                z: Int32(floor(state.mean.z / cellSize))
            ))
        }
        return Double(cells.count) * Double(cellSize * cellSize)
    }

    private func sampleRGB(
        worldPoint: SIMD3<Float>,
        worldToCam: simd_float4x4,
        intrinsics: simd_float3x3,
        yBase: UnsafePointer<UInt8>?, yWidth: Int, yHeight: Int, yRowBytes: Int,
        cbcrBase: UnsafePointer<UInt8>?, cbcrWidth: Int, cbcrHeight: Int, cbcrRowBytes: Int
    ) -> SIMD3<Float>? {
        guard let yBase, let cbcrBase, yWidth > 0, yHeight > 0 else { return nil }
        let camH = worldToCam * SIMD4<Float>(worldPoint.x, worldPoint.y, worldPoint.z, 1.0)
        // ARKit camera looks down -Z
        guard camH.z < -0.1 else { return nil }
        let proj = intrinsics * SIMD3<Float>(camH.x / (-camH.z), -camH.y / (-camH.z), 1.0)
        let u = Int(proj.x.rounded())
        let v = Int(proj.y.rounded())
        guard u >= 0, u < yWidth, v >= 0, v < yHeight else { return nil }

        let yVal = Float(yBase[v * yRowBytes + u])
        let cu = min(max(u / 2, 0), cbcrWidth - 1)
        let cv = min(max(v / 2, 0), cbcrHeight - 1)
        let cbcrOffset = cv * cbcrRowBytes + cu * 2
        let cb = Float(cbcrBase[cbcrOffset]) - 128.0
        let cr = Float(cbcrBase[cbcrOffset + 1]) - 128.0

        // ITU-R BT.601 full-range YCbCr -> RGB
        let r = min(max(yVal + 1.402 * cr, 0.0), 255.0)
        let g = min(max(yVal - 0.344136 * cb - 0.714136 * cr, 0.0), 255.0)
        let b = min(max(yVal + 1.772 * cb, 0.0), 255.0)
        return SIMD3<Float>(r, g, b)
    }
}

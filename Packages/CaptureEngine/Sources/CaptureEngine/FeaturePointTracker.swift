import Foundation
import CoreVideo
import simd
import JianshanDomain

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

/// Thread-safe online tracker keyed by ARKit `rawFeaturePoints.identifiers` (`UInt64`).
/// Features O(1) incremental verified point & coverage area counters, periodic eviction of stale
/// single-frame noise (bounded RAM), and real RGB sampling from camera YCbCr frames.
public final class FeaturePointTracker: @unchecked Sendable {
    private struct TrackState {
        var count: Int
        var mean: SIMD3<Float>
        var m2: Float
        var colorSum: SIMD3<Float>
        var colorCount: Int
        var camMin: SIMD3<Float>
        var camMax: SIMD3<Float>
        var lastFrameIndex: Int
        var isVerified: Bool
    }

    private struct CellKey: Hashable {
        let x: Int32
        let z: Int32
    }

    private let lock = NSLock()
    private var tracks: [UInt64: TrackState] = [:]
    private var coveredCells: Set<CellKey> = []
    private var verifiedCount: Int = 0
    private var ingestSequence: Int = 0
    private var lastCameraPos: SIMD3<Float>?
    private var totalVIOPathLength: Double = 0.0

    private let minObservations: Int
    private let maxStdDevMeters: Float
    private let maxCameraDistanceMeters: Float
    private let cellSizeMeters: Float = 0.25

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
        lock.lock()
        defer { lock.unlock() }
        tracks.removeAll(keepingCapacity: false)
        coveredCells.removeAll(keepingCapacity: false)
        verifiedCount = 0
        ingestSequence = 0
        lastCameraPos = nil
        totalVIOPathLength = 0.0
    }

    /// Returns accumulated VIO translation path length in meters (used by non-blocking baseline progress arc).
    public func vioPathLengthMeters() -> Double {
        lock.lock()
        defer { lock.unlock() }
        return totalVIOPathLength
    }

    /// O(1) telemetry snapshot safe to call from any thread without scanning all tracked points.
    public func fastStats() -> (verifiedCount: Int, coverageAreaSqMeters: Double) {
        lock.lock()
        defer { lock.unlock() }
        let area = Double(coveredCells.count) * Double(cellSizeMeters * cellSizeMeters)
        return (verifiedCount, area)
    }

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

        lock.lock()
        defer { lock.unlock() }
        if let prev = lastCameraPos {
            let step = Double(simd_distance(prev, camPos))
            if step > 0.002 && step < 1.5 { totalVIOPathLength += step }
        }
        lastCameraPos = camPos
        ingestSequence += 1
        let seq = ingestSequence

        for i in 0..<count {
            let pt = points[i]
            let dist = simd_distance(pt, camPos)
            guard dist > 0.15 && dist < maxCameraDistanceMeters else { continue }

            let id = identifiers[i]
            let sampledRGB = sampleRGB(
                worldPoint: pt,
                worldToCam: worldToCam,
                intrinsics: intrinsics,
                yBase: yBase, yWidth: yWidth, yHeight: yHeight, yRowBytes: yRowBytes,
                cbcrBase: cbcrBase, cbcrWidth: cbcrWidth, cbcrHeight: cbcrHeight, cbcrRowBytes: cbcrRowBytes
            )

            if var state = tracks[id] {
                if state.count >= 2 && simd_distance(pt, state.mean) > 0.35 {
                    continue
                }
                state.count += 1
                state.lastFrameIndex = seq
                state.camMin = simd_min(state.camMin, camPos)
                state.camMax = simd_max(state.camMax, camPos)
                let delta = pt - state.mean
                state.mean += delta / Float(state.count)
                let delta2 = pt - state.mean
                state.m2 += simd_dot(delta, delta2)
                if let rgb = sampledRGB {
                    state.colorSum += rgb
                    state.colorCount += 1
                }

                let variance = state.m2 / Float(max(1, state.count - 1))
                let nowVerified = state.count >= minObservations && sqrt(max(0, variance)) <= maxStdDevMeters
                if nowVerified && !state.isVerified {
                    verifiedCount += 1
                    coveredCells.insert(CellKey(
                        x: Int32(floor(state.mean.x / cellSizeMeters)),
                        z: Int32(floor(state.mean.z / cellSizeMeters))
                    ))
                } else if !nowVerified && state.isVerified {
                    verifiedCount = max(0, verifiedCount - 1)
                }
                state.isVerified = nowVerified
                tracks[id] = state
            } else {
                tracks[id] = TrackState(
                    count: 1,
                    mean: pt,
                    m2: 0.0,
                    colorSum: sampledRGB ?? .zero,
                    colorCount: sampledRGB != nil ? 1 : 0,
                    camMin: camPos,
                    camMax: camPos,
                    lastFrameIndex: seq,
                    isVerified: false
                )
            }
        }

        // Bound memory on long scans by periodically evicting stale 1-observation transient noise
        if seq % 60 == 0 && tracks.count > 18_000 {
            let staleCutoff = seq - 45
            tracks = tracks.filter { $0.value.count >= 2 || $0.value.lastFrameIndex >= staleCutoff }
        }
    }

    public func verifiedPoints(maxCount: Int? = nil) -> [VerifiedColoredPoint] {
        lock.lock()
        defer { lock.unlock() }
        let limit = maxCount ?? Int.max
        let strideStep = (limit < verifiedCount && limit > 0) ? max(1, verifiedCount / limit) : 1
        var result: [VerifiedColoredPoint] = []
        result.reserveCapacity(min(verifiedCount, limit))

        var seen = 0
        for state in tracks.values where state.isVerified {
            defer { seen += 1 }
            if strideStep > 1 && (seen % strideStep != 0) { continue }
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
            if result.count >= limit { break }
        }
        return result
    }

    /// Exports baseline- and stability-weighted scale prior anchors for `DepthKit.MetricScaleLockSolver`
    /// and Cloud COLMAP (`raw_capture/scale_priors.bin`, RFC v2.0 §5.2.1).
    public func exportScalePriorBundle(
        hasLiDARDepth: Bool = false,
        horizontalPlaneHeights: [Double] = [],
        aprilTagObservations: [AprilTagScaleObservation] = [],
        maxAnchors: Int = 2500
    ) -> ScalePriorBundle {
        lock.lock()
        defer { lock.unlock() }
        var anchors: [ScalePriorAnchor] = []
        anchors.reserveCapacity(min(tracks.count, maxAnchors))

        for (id, state) in tracks {
            guard state.count >= 4 else { continue }
            let variance = state.m2 / Float(max(1, state.count - 1))
            let stdDev = sqrt(max(0, variance))
            guard stdDev <= 0.045 else { continue }
            let baseline = simd_distance(state.camMin, state.camMax)
            guard baseline >= 0.06 else { continue }

            let obsFactor = min(Float(state.count), 20.0) / 20.0
            let baseFactor = min(baseline, 0.50) / 0.50
            let varFactor = 1.0 / (1.0 + (stdDev / 0.02) * (stdDev / 0.02))
            let weight = obsFactor * baseFactor * varFactor

            let rgb: [UInt8]
            if state.colorCount > 0 {
                let avg = state.colorSum / Float(state.colorCount)
                rgb = [
                    UInt8(clamping: Int(avg.x.rounded())),
                    UInt8(clamping: Int(avg.y.rounded())),
                    UInt8(clamping: Int(avg.z.rounded()))
                ]
            } else {
                rgb = [148, 152, 146]
            }
            anchors.append(ScalePriorAnchor(
                id: id,
                position: [Double(state.mean.x), Double(state.mean.y), Double(state.mean.z)],
                color: rgb,
                observations: state.count,
                stdDevMeters: stdDev,
                maxBaselineMeters: baseline,
                weight: weight
            ))
        }
        anchors.sort { $0.weight > $1.weight }
        if anchors.count > maxAnchors {
            anchors = Array(anchors.prefix(maxAnchors))
        }
        return ScalePriorBundle(
            schemaVersion: 2,
            hasLiDARDepth: hasLiDARDepth,
            totalVIOPathLengthMeters: totalVIOPathLength,
            anchors: anchors,
            horizontalPlaneHeights: horizontalPlaneHeights,
            aprilTagObservations: aprilTagObservations
        )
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

        let r = min(max(yVal + 1.402 * cr, 0.0), 255.0)
        let g = min(max(yVal - 0.344136 * cb - 0.714136 * cr, 0.0), 255.0)
        let b = min(max(yVal + 1.772 * cb, 0.0), 255.0)
        return SIMD3<Float>(r, g, b)
    }
}

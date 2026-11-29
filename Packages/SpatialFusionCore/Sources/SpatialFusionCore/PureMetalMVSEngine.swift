import Foundation
import Metal
import simd

/// Universal Pure-Metal Multi-View Stereo engine (Apple5 / A12+ compatible, zero MLX dependency).
/// Runs Improved 5x5 Census, Multi-View Plane-Sweep Cost Volume, Edge-Preserving 5x5 Cost Aggregation,
/// Sub-Pixel Winner-Take-All Depth, and Multi-View Geometric Consistency directly on Metal GPU.
public final class PureMetalMVSEngine: @unchecked Sendable {

    public struct Keyframe: Sendable {
        public let index: Int
        public let width: Int
        public let height: Int
        /// OpenCV intrinsics (fx, fy, cx, cy) at `width x height`.
        public let fx: Float
        public let fy: Float
        public let cx: Float
        public let cy: Float
        /// ARKit camera-to-world (OpenGL convention: +X right, +Y up, -Z forward).
        public let cameraToWorld: simd_float4x4
        /// OpenCV world-to-camera (row-major 4x4, +X right, +Y down, +Z forward).
        public let w2cCV: simd_float4x4
        public let cameraCenter: SIMD3<Float>
        public let forwardDir: SIMD3<Float>
        public let luma: [UInt8]
        public let rgba: [UInt8]
        public var census: [UInt32]
        public var rawDepth: [Float]?
        public var rawConf: [Float]?

        public init(
            index: Int,
            width: Int,
            height: Int,
            fx: Float,
            fy: Float,
            cx: Float,
            cy: Float,
            cameraToWorld: simd_float4x4,
            luma: [UInt8],
            rgba: [UInt8],
            census: [UInt32] = []
        ) {
            self.index = index
            self.width = width
            self.height = height
            self.fx = fx
            self.fy = fy
            self.cx = cx
            self.cy = cy
            self.cameraToWorld = cameraToWorld
            let flipYZ = simd_float4x4(diagonal: SIMD4<Float>(1, -1, -1, 1))
            self.w2cCV = flipYZ * cameraToWorld.inverse
            self.cameraCenter = SIMD3<Float>(cameraToWorld.columns.3.x, cameraToWorld.columns.3.y, cameraToWorld.columns.3.z)
            self.forwardDir = simd_normalize(-SIMD3<Float>(cameraToWorld.columns.2.x, cameraToWorld.columns.2.y, cameraToWorld.columns.2.z))
            self.luma = luma
            self.rgba = rgba
            self.census = census
        }
    }

    public struct DepthResult: Sendable {
        public let width: Int
        public let height: Int
        public let depths: [Float]
        public let confidence: [Float]
        public let validPixelCount: Int
    }

    private struct MVSCensusParams {
        var width: UInt32
        var height: UInt32
    }

    private struct MVSSweepParams {
        var width: UInt32
        var height: UInt32
        var numDepths: UInt32
        var numRefs: UInt32
        var fx: Float
        var fy: Float
        var cx: Float
        var cy: Float
    }

    private struct MVSRefView {
        var r00: Float; var r01: Float; var r02: Float
        var r10: Float; var r11: Float; var r12: Float
        var r20: Float; var r21: Float; var r22: Float
        var tx: Float; var ty: Float; var tz: Float
        var fx: Float; var fy: Float; var cx: Float; var cy: Float
    }

    private struct MVSConsistencyParams {
        var width: UInt32
        var height: UInt32
        var numNeighbors: UInt32
        var minConsistent: UInt32
        var maxRelError: Float
        var fx: Float
        var fy: Float
        var cx: Float
        var cy: Float
    }

    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let censusPSO: MTLComputePipelineState?
    private let sweepPSO: MTLComputePipelineState?
    private let aggPSO: MTLComputePipelineState?
    private let wtaPSO: MTLComputePipelineState?
    private let consistencyPSO: MTLComputePipelineState?

    public var isAvailable: Bool {
        device != nil && commandQueue != nil && censusPSO != nil && sweepPSO != nil && aggPSO != nil && wtaPSO != nil && consistencyPSO != nil
    }

    public init() {
        let dev = MTLCreateSystemDefaultDevice()
        self.device = dev
        self.commandQueue = dev?.makeCommandQueue()
        if let dev, let lib = try? dev.makeDefaultLibrary(bundle: Bundle.module) {
            self.censusPSO = lib.makeFunction(name: "mvs_census_5x5").flatMap { try? dev.makeComputePipelineState(function: $0) }
            self.sweepPSO = lib.makeFunction(name: "mvs_plane_sweep_cost").flatMap { try? dev.makeComputePipelineState(function: $0) }
            self.aggPSO = lib.makeFunction(name: "mvs_cost_aggregate_5x5").flatMap { try? dev.makeComputePipelineState(function: $0) }
            self.wtaPSO = lib.makeFunction(name: "mvs_wta_depth").flatMap { try? dev.makeComputePipelineState(function: $0) }
            self.consistencyPSO = lib.makeFunction(name: "mvs_consistency_filter").flatMap { try? dev.makeComputePipelineState(function: $0) }
        } else {
            self.censusPSO = nil
            self.sweepPSO = nil
            self.aggPSO = nil
            self.wtaPSO = nil
            self.consistencyPSO = nil
        }
    }

    /// Computes 25-bit Improved Census Transform for a grayscale image.
    public func computeCensus(luma: [UInt8], width: Int, height: Int) -> [UInt32] {
        let n = width * height
        guard n > 0, luma.count == n else { return [] }
        guard let device, let commandQueue, let censusPSO else {
            return computeCensusCPU(luma: luma, width: width, height: height)
        }
        guard let inBuf = device.makeBuffer(bytes: luma, length: n, options: .storageModeShared),
              let outBuf = device.makeBuffer(length: n * MemoryLayout<UInt32>.stride, options: .storageModeShared),
              let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            return computeCensusCPU(luma: luma, width: width, height: height)
        }
        var params = MVSCensusParams(width: UInt32(width), height: UInt32(height))
        enc.setComputePipelineState(censusPSO)
        enc.setBuffer(inBuf, offset: 0, index: 0)
        enc.setBuffer(outBuf, offset: 0, index: 1)
        enc.setBytes(&params, length: MemoryLayout<MVSCensusParams>.stride, index: 2)
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: width, height: height, depth: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let ptr = outBuf.contents().bindMemory(to: UInt32.self, capacity: n)
        return Array(UnsafeBufferPointer(start: ptr, count: n))
    }

    /// Selects up to `maxRefs` optimal reference views for `target` based on baseline distance and viewing angle.
    public static func selectReferences(
        target: Keyframe,
        candidates: [Keyframe],
        maxRefs: Int = 4,
        minBaseline: Float = 0.04,
        maxBaseline: Float = 1.2,
        maxAngleDeg: Float = 42.0
    ) -> [Keyframe] {
        let cosMin = cos(maxAngleDeg * .pi / 180.0)
        let scored: [(kf: Keyframe, score: Float)] = candidates.compactMap { cand in
            guard cand.index != target.index,
                  cand.width == target.width, cand.height == target.height,
                  cand.census.count == cand.width * cand.height else { return nil }
            let dist = simd_distance(target.cameraCenter, cand.cameraCenter)
            guard dist >= minBaseline, dist <= maxBaseline else { return nil }
            let cosAngle = simd_dot(target.forwardDir, cand.forwardDir)
            guard cosAngle >= cosMin else { return nil }
            // Sweet-spot baseline around 0.15m..0.30m + strong view overlap
            let idealDist: Float = 0.18
            let distScore = exp(-pow((dist - idealDist) / 0.22, 2.0))
            return (cand, distScore * max(0.1, cosAngle))
        }
        return scored.sorted { $0.score > $1.score }.prefix(maxRefs).map(\.kf)
    }

    /// Runs GPU Plane-Sweep + Edge-Preserving 5x5 Aggregation + Sub-Pixel WTA Depth.
    public func estimateDepth(
        target: Keyframe,
        references: [Keyframe],
        depthMin: Float = 0.25,
        depthMax: Float = 4.5,
        numDepths: Int = 48
    ) -> DepthResult? {
        let w = target.width
        let h = target.height
        let n = w * h
        guard n > 0, !references.isEmpty,
              target.census.count == n, target.luma.count == n,
              let device, let commandQueue,
              let sweepPSO, let aggPSO, let wtaPSO else {
            return nil
        }

        let refs = Array(references.prefix(4))
        var refViews: [MVSRefView] = []
        refViews.reserveCapacity(refs.count)
        var refCensusFlat: [UInt32] = []
        refCensusFlat.reserveCapacity(refs.count * n)

        let targetC2WCV = target.w2cCV.inverse
        for r in refs {
            let rel = r.w2cCV * targetC2WCV
            refViews.append(makeRefView(rel: rel, fx: r.fx, fy: r.fy, cx: r.cx, cy: r.cy))
            refCensusFlat.append(contentsOf: r.census)
        }

        let invMin = 1.0 / max(depthMax, 0.5)
        let invMax = 1.0 / max(depthMin, 0.15)
        let K = max(16, min(64, numDepths))
        var depths = [Float](repeating: 0, count: K)
        for k in 0..<K {
            let t = Float(k) / Float(K - 1)
            depths[k] = 1.0 / (invMin + t * (invMax - invMin))
        }

        guard let tCensusBuf = device.makeBuffer(bytes: target.census, length: n * 4, options: .storageModeShared),
              let rCensusBuf = device.makeBuffer(bytes: refCensusFlat, length: refCensusFlat.count * 4, options: .storageModeShared),
              let refsBuf = device.makeBuffer(bytes: refViews, length: refViews.count * MemoryLayout<MVSRefView>.stride, options: .storageModeShared),
              let depthsBuf = device.makeBuffer(bytes: depths, length: K * 4, options: .storageModeShared),
              let lumaBuf = device.makeBuffer(bytes: target.luma, length: n, options: .storageModeShared),
              let costBuf = device.makeBuffer(length: n * K, options: .storageModePrivate),
              let aggBuf = device.makeBuffer(length: n * K * 2, options: .storageModePrivate),
              let depthOutBuf = device.makeBuffer(length: n * 4, options: .storageModeShared),
              let confOutBuf = device.makeBuffer(length: n * 4, options: .storageModeShared),
              let cmd = commandQueue.makeCommandBuffer() else {
            return nil
        }

        var params = MVSSweepParams(
            width: UInt32(w), height: UInt32(h),
            numDepths: UInt32(K), numRefs: UInt32(refs.count),
            fx: target.fx, fy: target.fy, cx: target.cx, cy: target.cy
        )

        if let enc = cmd.makeComputeCommandEncoder() {
            enc.setComputePipelineState(sweepPSO)
            enc.setBuffer(tCensusBuf, offset: 0, index: 0)
            enc.setBuffer(rCensusBuf, offset: 0, index: 1)
            enc.setBuffer(refsBuf, offset: 0, index: 2)
            enc.setBuffer(depthsBuf, offset: 0, index: 3)
            enc.setBuffer(costBuf, offset: 0, index: 4)
            enc.setBytes(&params, length: MemoryLayout<MVSSweepParams>.stride, index: 5)
            enc.dispatchThreads(MTLSize(width: w, height: h, depth: K), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))

            enc.setComputePipelineState(aggPSO)
            enc.setBuffer(costBuf, offset: 0, index: 0)
            enc.setBuffer(lumaBuf, offset: 0, index: 1)
            enc.setBuffer(aggBuf, offset: 0, index: 2)
            enc.setBytes(&params, length: MemoryLayout<MVSSweepParams>.stride, index: 3)
            enc.dispatchThreads(MTLSize(width: w, height: h, depth: K), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 4))

            enc.setComputePipelineState(wtaPSO)
            enc.setBuffer(aggBuf, offset: 0, index: 0)
            enc.setBuffer(depthsBuf, offset: 0, index: 1)
            enc.setBuffer(depthOutBuf, offset: 0, index: 2)
            enc.setBuffer(confOutBuf, offset: 0, index: 3)
            enc.setBytes(&params, length: MemoryLayout<MVSSweepParams>.stride, index: 4)
            enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            enc.endEncoding()
        }

        cmd.commit()
        cmd.waitUntilCompleted()

        let dPtr = depthOutBuf.contents().bindMemory(to: Float.self, capacity: n)
        let cPtr = confOutBuf.contents().bindMemory(to: Float.self, capacity: n)
        let outD = Array(UnsafeBufferPointer(start: dPtr, count: n))
        let outC = Array(UnsafeBufferPointer(start: cPtr, count: n))
        var valid = 0
        for v in outD where v > 0.12 { valid += 1 }
        return DepthResult(width: w, height: h, depths: outD, confidence: outC, validPixelCount: valid)
    }

    /// Multi-view geometric depth consistency filter: removes floating air outliers.
    public func filterConsistency(
        target: Keyframe,
        targetDepth: [Float],
        targetConf: [Float],
        neighbors: [(kf: Keyframe, depth: [Float])],
        minConsistent: Int = 1,
        maxRelError: Float = 0.04
    ) -> DepthResult {
        let w = target.width
        let h = target.height
        let n = w * h
        let validNeighbors = neighbors.filter { $0.depth.count == n }.prefix(6)
        guard !validNeighbors.isEmpty,
              let device, let commandQueue, let consistencyPSO else {
            var valid = 0
            for v in targetDepth where v > 0.12 { valid += 1 }
            return DepthResult(width: w, height: h, depths: targetDepth, confidence: targetConf, validPixelCount: valid)
        }

        var nbViews: [MVSRefView] = []
        var nbDepthFlat: [Float] = []
        nbDepthFlat.reserveCapacity(validNeighbors.count * n)
        let targetC2WCV = target.w2cCV.inverse
        for item in validNeighbors {
            let rel = item.kf.w2cCV * targetC2WCV
            nbViews.append(makeRefView(rel: rel, fx: item.kf.fx, fy: item.kf.fy, cx: item.kf.cx, cy: item.kf.cy))
            nbDepthFlat.append(contentsOf: item.depth)
        }

        guard let tDBuf = device.makeBuffer(bytes: targetDepth, length: n * 4, options: .storageModeShared),
              let tCBuf = device.makeBuffer(bytes: targetConf, length: n * 4, options: .storageModeShared),
              let nDBuf = device.makeBuffer(bytes: nbDepthFlat, length: nbDepthFlat.count * 4, options: .storageModeShared),
              let nVBuf = device.makeBuffer(bytes: nbViews, length: nbViews.count * MemoryLayout<MVSRefView>.stride, options: .storageModeShared),
              let outDBuf = device.makeBuffer(length: n * 4, options: .storageModeShared),
              let outCBuf = device.makeBuffer(length: n * 4, options: .storageModeShared),
              let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            return DepthResult(width: w, height: h, depths: targetDepth, confidence: targetConf, validPixelCount: 0)
        }

        var params = MVSConsistencyParams(
            width: UInt32(w), height: UInt32(h),
            numNeighbors: UInt32(nbViews.count),
            minConsistent: UInt32(max(1, min(minConsistent, nbViews.count))),
            maxRelError: maxRelError,
            fx: target.fx, fy: target.fy, cx: target.cx, cy: target.cy
        )
        enc.setComputePipelineState(consistencyPSO)
        enc.setBuffer(tDBuf, offset: 0, index: 0)
        enc.setBuffer(tCBuf, offset: 0, index: 1)
        enc.setBuffer(nDBuf, offset: 0, index: 2)
        enc.setBuffer(nVBuf, offset: 0, index: 3)
        enc.setBuffer(outDBuf, offset: 0, index: 4)
        enc.setBuffer(outCBuf, offset: 0, index: 5)
        enc.setBytes(&params, length: MemoryLayout<MVSConsistencyParams>.stride, index: 6)
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let dPtr = outDBuf.contents().bindMemory(to: Float.self, capacity: n)
        let cPtr = outCBuf.contents().bindMemory(to: Float.self, capacity: n)
        let outD = Array(UnsafeBufferPointer(start: dPtr, count: n))
        let outC = Array(UnsafeBufferPointer(start: cPtr, count: n))
        var valid = 0
        for v in outD where v > 0.12 { valid += 1 }
        return DepthResult(width: w, height: h, depths: outD, confidence: outC, validPixelCount: valid)
    }

    private func makeRefView(rel: simd_float4x4, fx: Float, fy: Float, cx: Float, cy: Float) -> MVSRefView {
        MVSRefView(
            r00: rel.columns.0.x, r01: rel.columns.1.x, r02: rel.columns.2.x,
            r10: rel.columns.0.y, r11: rel.columns.1.y, r12: rel.columns.2.y,
            r20: rel.columns.0.z, r21: rel.columns.1.z, r22: rel.columns.2.z,
            tx: rel.columns.3.x, ty: rel.columns.3.y, tz: rel.columns.3.z,
            fx: fx, fy: fy, cx: cx, cy: cy
        )
    }

    private func computeCensusCPU(luma: [UInt8], width: Int, height: Int) -> [UInt32] {
        var out = [UInt32](repeating: 0, count: width * height)
        for y in 0..<height {
            for x in 0..<width {
                var sum: Float = 0
                var vals = [Float](repeating: 0, count: 25)
                var idx = 0
                for dy in -2...2 {
                    let sy = max(0, min(height - 1, y + dy))
                    for dx in -2...2 {
                        let sx = max(0, min(width - 1, x + dx))
                        let v = Float(luma[sy * width + sx])
                        vals[idx] = v
                        idx += 1
                        sum += v
                    }
                }
                let mean = sum * 0.04
                var bits: UInt32 = 0
                for i in 0..<25 where vals[i] >= mean {
                    bits |= (1 << UInt32(i))
                }
                out[y * width + x] = bits
            }
        }
        return out
    }
}

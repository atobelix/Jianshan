import Foundation
import simd
import SpatialFusionCore

/// Immutable 3D triangle mesh payload pushed to `LiveScanMetalView` during active scanning.
/// Every vertex sits strictly on a real multi-view verified (or LiDAR) 3D surface — zero air curtains.
public struct LiveMeshRenderData: Sendable {
    /// Filled triangles: `SIMD4(x, y, z, coverage)` (3 vertices per triangle).
    public let fillVertices: [SIMD4<Float>]
    /// Wireframe edges: `SIMD4(x, y, z, coverage)` (2 vertices per segment).
    public let edgeVertices: [SIMD4<Float>]
    public let activeChunkCount: Int

    public init(fillVertices: [SIMD4<Float>], edgeVertices: [SIMD4<Float>], activeChunkCount: Int) {
        self.fillVertices = fillVertices
        self.edgeVertices = edgeVertices
        self.activeChunkCount = activeChunkCount
    }
}

/// Real-time 3D Volumetric Pure-Metal MVS + TSDF Surface Nets live preview engine.
/// Zero MLX dependency — runs identically on A12 (Apple5 / iPhone XS Max) through A18.
/// Only renders true 3D surfaces verified by multi-view stereo consistency (or LiDAR depth),
/// locked strictly to physical objects in ARKit world space.
public final class LiveMVSPreviewEngine: @unchecked Sendable {

    private actor Worker {
        private let mvs = PureMetalMVSEngine()
        private let tsdf: TSDFFusionEngine
        private var keyframes: [PureMetalMVSEngine.Keyframe] = []
        private let maxSlidingWindow = 14
        private var generation: Int = 0
        private var stopped: Bool = false
        private let onMeshUpdated: @Sendable (LiveMeshRenderData) -> Void

        init(onMeshUpdated: @escaping @Sendable (LiveMeshRenderData) -> Void) {
            self.tsdf = TSDFFusionEngine(voxelSize: 0.038, maxChunks: 1536)
            self.onMeshUpdated = onMeshUpdated
        }

        func reset() async {
            generation &+= 1
            stopped = false
            keyframes.removeAll(keepingCapacity: true)
            await tsdf.reset()
        }

        func stop() {
            stopped = true
        }

        func processLiDARDepth(
            depths: [Float],
            confidence: [Float],
            width: Int,
            height: Int,
            fx: Float,
            fy: Float,
            cx: Float,
            cy: Float,
            cameraToWorld: simd_float4x4,
            expectedGen: Int
        ) async {
            guard !stopped, generation == expectedGen else { return }
            let input = FusionDepthInput(
                width: width,
                height: height,
                depths: depths,
                confidence: confidence,
                rgbBytes: [],
                camToWorld: cameraToWorld,
                fx: fx, fy: fy, cx: cx, cy: cy,
                isLiDAR: true
            )
            _ = await tsdf.integrate(input, sampleStride: 2, frameBaseWeight: 1.0, preferGPU: true)
            guard !stopped, generation == expectedGen else { return }
            let snap = await tsdf.extractIncrementalLiveSnapshot(minConfidenceWeight: 0.75)
            emitSnapshot(snap)
        }

        func processPureVisionFrame(
            luma: [UInt8],
            width: Int,
            height: Int,
            fx: Float,
            fy: Float,
            cx: Float,
            cy: Float,
            cameraToWorld: simd_float4x4,
            expectedGen: Int
        ) async {
            guard !stopped, generation == expectedGen else { return }
            let census = mvs.computeCensus(luma: luma, width: width, height: height)
            guard census.count == width * height, !stopped, generation == expectedGen else { return }

            let nextIndex = (keyframes.last?.index ?? -1) + 1
            var kf = PureMetalMVSEngine.Keyframe(
                index: nextIndex,
                width: width,
                height: height,
                fx: fx, fy: fy, cx: cx, cy: cy,
                cameraToWorld: cameraToWorld,
                luma: luma,
                rgba: [],
                census: census
            )

            // Require >= 5cm parallax baseline so stereo triangulation depth is physically accurate
            let refs = PureMetalMVSEngine.selectReferences(
                target: kf,
                candidates: keyframes,
                maxRefs: 3,
                minBaseline: 0.05,
                maxBaseline: 1.2,
                maxAngleDeg: 40.0
            )

            if !refs.isEmpty,
               let raw = mvs.estimateDepth(target: kf, references: refs, depthMin: 0.22, depthMax: 3.8, numDepths: 48),
               raw.validPixelCount >= 120 {
                kf.rawDepth = raw.depths
                kf.rawConf = raw.confidence

                let nbDepths: [(kf: PureMetalMVSEngine.Keyframe, depth: [Float])] = keyframes.compactMap { prev in
                    guard let d = prev.rawDepth else { return nil }
                    return (prev, d)
                }
                if !nbDepths.isEmpty {
                    let verified = mvs.filterConsistency(
                        target: kf,
                        targetDepth: raw.depths,
                        targetConf: raw.confidence,
                        neighbors: Array(nbDepths.suffix(4)),
                        minConsistent: 1,
                        maxRelError: 0.04
                    )
                    if verified.validPixelCount >= 80, !stopped, generation == expectedGen {
                        let input = FusionDepthInput(
                            width: width,
                            height: height,
                            depths: verified.depths,
                            confidence: verified.confidence,
                            rgbBytes: [],
                            camToWorld: cameraToWorld,
                            fx: fx, fy: fy, cx: cx, cy: cy,
                            isLiDAR: false
                        )
                        _ = await tsdf.integrate(input, sampleStride: 1, frameBaseWeight: 1.0, preferGPU: true)
                        guard !stopped, generation == expectedGen else { return }
                        let snap = await tsdf.extractIncrementalLiveSnapshot(minConfidenceWeight: 0.75)
                        emitSnapshot(snap)
                    }
                }
            }

            keyframes.append(kf)
            if keyframes.count > maxSlidingWindow {
                keyframes.removeFirst(keyframes.count - maxSlidingWindow)
            }
        }

        private func emitSnapshot(_ snap: UnifiedLiveMeshSnapshot) {
            let triCount = snap.indices.count / 3
            guard triCount > 0 else { return }
            let cappedTris = min(triCount, 28_000)
            var fillVerts: [SIMD4<Float>] = []
            var edgeVerts: [SIMD4<Float>] = []
            fillVerts.reserveCapacity(cappedTris * 3)
            edgeVerts.reserveCapacity(cappedTris * 6)

            for t in 0..<cappedTris {
                let i0 = Int(snap.indices[t * 3 + 0])
                let i1 = Int(snap.indices[t * 3 + 1])
                let i2 = Int(snap.indices[t * 3 + 2])
                guard i0 < snap.positions.count, i1 < snap.positions.count, i2 < snap.positions.count else { continue }
                let p0 = snap.positions[i0], p1 = snap.positions[i1], p2 = snap.positions[i2]
                let c0 = simd_clamp((snap.confidences[i0] - 0.8) / 3.5, 0.0, 1.0)
                let c1 = simd_clamp((snap.confidences[i1] - 0.8) / 3.5, 0.0, 1.0)
                let c2 = simd_clamp((snap.confidences[i2] - 0.8) / 3.5, 0.0, 1.0)
                let v0 = SIMD4<Float>(p0.x, p0.y, p0.z, c0)
                let v1 = SIMD4<Float>(p1.x, p1.y, p1.z, c1)
                let v2 = SIMD4<Float>(p2.x, p2.y, p2.z, c2)
                fillVerts.append(v0); fillVerts.append(v1); fillVerts.append(v2)
                edgeVerts.append(v0); edgeVerts.append(v1)
                edgeVerts.append(v1); edgeVerts.append(v2)
                edgeVerts.append(v2); edgeVerts.append(v0)
            }
            onMeshUpdated(LiveMeshRenderData(
                fillVertices: fillVerts,
                edgeVertices: edgeVerts,
                activeChunkCount: snap.activeChunkCount
            ))
        }
    }

    private let worker: Worker
    private let lock = NSLock()
    private var backlog = 0
    private var stopped = false
    private var generation = 0
    private let maxBacklog: Int

    public init(
        maxBacklog: Int = 1,
        onMeshUpdated: @escaping @Sendable (LiveMeshRenderData) -> Void
    ) {
        self.maxBacklog = max(1, maxBacklog)
        self.worker = Worker(onMeshUpdated: onMeshUpdated)
    }

    public func reset() {
        lock.lock()
        stopped = false
        backlog = 0
        generation &+= 1
        lock.unlock()
        let w = worker
        Task.detached(priority: .userInitiated) {
            await w.reset()
        }
    }

    /// Submits one downscaled luma keyframe (~256px long side) off the ARSession callback thread.
    public func submitPureVisionFrame(
        luma: [UInt8],
        width: Int,
        height: Int,
        fx: Float,
        fy: Float,
        cx: Float,
        cy: Float,
        cameraToWorld: simd_float4x4
    ) {
        guard width >= 32, height >= 32, luma.count == width * height else { return }
        lock.lock()
        if stopped || backlog >= maxBacklog {
            lock.unlock()
            return
        }
        backlog += 1
        let gen = generation
        lock.unlock()

        let w = worker
        Task.detached(priority: .userInitiated) { [weak self] in
            defer {
                if let self {
                    self.lock.lock()
                    self.backlog = max(0, self.backlog - 1)
                    self.lock.unlock()
                }
            }
            await w.processPureVisionFrame(
                luma: luma, width: width, height: height,
                fx: fx, fy: fy, cx: cx, cy: cy,
                cameraToWorld: cameraToWorld, expectedGen: gen
            )
        }
    }

    /// Submits a LiDAR metric depth frame on Pro devices for instant millimeter-snapped live 3D mesh.
    public func submitLiDARDepth(
        depths: [Float],
        confidence: [Float],
        width: Int,
        height: Int,
        fx: Float,
        fy: Float,
        cx: Float,
        cy: Float,
        cameraToWorld: simd_float4x4
    ) {
        guard width >= 32, height >= 32, depths.count == width * height else { return }
        lock.lock()
        if stopped || backlog >= maxBacklog {
            lock.unlock()
            return
        }
        backlog += 1
        let gen = generation
        lock.unlock()

        let w = worker
        Task.detached(priority: .userInitiated) { [weak self] in
            defer {
                if let self {
                    self.lock.lock()
                    self.backlog = max(0, self.backlog - 1)
                    self.lock.unlock()
                }
            }
            await w.processLiDARDepth(
                depths: depths, confidence: confidence,
                width: width, height: height,
                fx: fx, fy: fy, cx: cx, cy: cy,
                cameraToWorld: cameraToWorld, expectedGen: gen
            )
        }
    }

    public func stopAndDrain() {
        lock.lock()
        stopped = true
        generation &+= 1
        lock.unlock()
        let w = worker
        Task.detached(priority: .utility) {
            await w.stop()
        }
    }
}

import Foundation
import simd
import SpatialFusionCore

/// Universal live Pure-Metal MVS + Single Continuous Adaptive Subdividing Mesh engine.
/// Zero MLX dependency — runs identically on iPhone XS Max (A12 / Apple5) and all newer iPhones.
/// Combines immediate ARKit VIO 3D feature anchoring with multi-view-consistent Pure-Metal MVS
/// dense depth to drive ONE unbroken adaptive triangle mesh that hugs real 3D surfaces.
public final class LiveMVSPreviewEngine: @unchecked Sendable {

    private let queue = DispatchQueue(label: "com.jianshan.live-mvs", qos: .userInitiated)
    private let lock = NSLock()
    private var backlog = 0
    private var stopped = false
    private let maxBacklog: Int

    private let mvs = PureMetalMVSEngine()
    private let adaptiveMesh = AdaptiveSurfaceMesh()
    private var keyframes: [PureMetalMVSEngine.Keyframe] = []
    private let maxSlidingWindow = 14
    private let onMeshUpdated: @Sendable (AdaptiveSurfaceMesh.MeshRenderData) -> Void

    public init(
        maxBacklog: Int = 2,
        onMeshUpdated: @escaping @Sendable (AdaptiveSurfaceMesh.MeshRenderData) -> Void
    ) {
        self.maxBacklog = maxBacklog
        self.onMeshUpdated = onMeshUpdated
    }

    public func reset() {
        lock.lock()
        stopped = false
        backlog = 0
        lock.unlock()
        queue.async { [self] in
            self.keyframes.removeAll(keepingCapacity: true)
            self.adaptiveMesh.reset()
        }
    }

    /// Immediately anchors and drapes the single continuous mesh onto real-time ARKit 3D VIO points
    /// so the user sees ONE connected mesh hugging the scene right from frame 1 of recording.
    public func submitARKitPoints(
        points: [SIMD3<Float>],
        cameraTransform: simd_float4x4
    ) {
        lock.lock()
        let isStopped = stopped
        lock.unlock()
        if isStopped { return }

        queue.async { [self] in
            lock.lock()
            let stoppedNow = stopped
            lock.unlock()
            if stoppedNow { return }

            if let meshData = adaptiveMesh.integrateARKitPoints(points: points, cameraTransform: cameraTransform) {
                onMeshUpdated(meshData)
            }
        }
    }

    /// Submits one downscaled RGB keyframe (~256px long side) off the ARSession callback thread.
    public func submit(
        rgba: [UInt8],
        luma: [UInt8],
        width: Int,
        height: Int,
        fx: Float,
        fy: Float,
        cx: Float,
        cy: Float,
        cameraToWorld: simd_float4x4
    ) {
        guard width >= 32, height >= 32,
              luma.count == width * height,
              rgba.count == width * height * 4 else { return }

        lock.lock()
        if stopped { lock.unlock(); return }
        let accept = backlog < maxBacklog
        if accept { backlog += 1 }
        lock.unlock()
        guard accept else { return }

        queue.async { [self] in
            defer {
                lock.lock()
                backlog = max(0, backlog - 1)
                lock.unlock()
            }
            lock.lock()
            let isStopped = stopped
            lock.unlock()
            if isStopped { return }

            let census = mvs.computeCensus(luma: luma, width: width, height: height)
            guard census.count == width * height else { return }

            let nextIndex = (keyframes.last?.index ?? -1) + 1
            var kf = PureMetalMVSEngine.Keyframe(
                index: nextIndex,
                width: width,
                height: height,
                fx: fx,
                fy: fy,
                cx: cx,
                cy: cy,
                cameraToWorld: cameraToWorld,
                luma: luma,
                rgba: rgba,
                census: census
            )

            // Require >= 6.5cm baseline so triangulation parallax is accurate
            let refs = PureMetalMVSEngine.selectReferences(
                target: kf,
                candidates: keyframes,
                maxRefs: 3,
                minBaseline: 0.065,
                maxBaseline: 1.2,
                maxAngleDeg: 40.0
            )

            if !refs.isEmpty,
               let raw = mvs.estimateDepth(target: kf, references: refs, depthMin: 0.25, depthMax: 4.5, numDepths: 48),
               raw.validPixelCount >= 140 {
                kf.rawDepth = raw.depths
                kf.rawConf = raw.confidence

                // ALWAYS require multi-view consistency against at least 1 neighbor before deforming the mesh
                let nbDepths: [(kf: PureMetalMVSEngine.Keyframe, depth: [Float])] = keyframes.compactMap { prev in
                    guard let d = prev.rawDepth else { return nil }
                    return (prev, d)
                }
                if !nbDepths.isEmpty {
                    let finalDepth = mvs.filterConsistency(
                        target: kf,
                        targetDepth: raw.depths,
                        targetConf: raw.confidence,
                        neighbors: Array(nbDepths.suffix(4)),
                        minConsistent: 1,
                        maxRelError: 0.05
                    )
                    if finalDepth.validPixelCount >= 80,
                       let meshData = adaptiveMesh.integrateMVSDepth(
                           keyframe: kf,
                           depth: finalDepth.depths,
                           confidence: finalDepth.confidence
                       ) {
                        onMeshUpdated(meshData)
                    }
                }
            }

            keyframes.append(kf)
            if keyframes.count > maxSlidingWindow {
                keyframes.removeFirst(keyframes.count - maxSlidingWindow)
            }
        }
    }

    public func stopAndDrain() {
        lock.lock()
        stopped = true
        lock.unlock()
        queue.sync {}
    }
}

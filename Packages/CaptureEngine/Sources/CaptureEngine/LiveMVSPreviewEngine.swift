import Foundation
import simd
import SpatialFusionCore

/// Universal live Pure-Metal MVS + Single Continuous Adaptive Subdividing Mesh engine.
/// Zero MLX dependency — runs identically on iPhone XS Max (A12 / Apple5) and all newer iPhones.
/// Eliminates floating air outliers via multi-view geometric consistency and drives ONE connected
/// adaptive triangle mesh that starts coarse and splits into finer triangles to hug real 3D geometry.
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

    /// Submits one downscaled RGB keyframe (recommended ~192x144) off the ARSession callback thread.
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

            // Select optimal baseline reference frames from the sliding window
            let refs = PureMetalMVSEngine.selectReferences(
                target: kf,
                candidates: keyframes,
                maxRefs: 3,
                minBaseline: 0.035,
                maxBaseline: 1.0,
                maxAngleDeg: 40.0
            )

            if !refs.isEmpty,
               let raw = mvs.estimateDepth(target: kf, references: refs, depthMin: 0.25, depthMax: 4.5, numDepths: 48),
               raw.validPixelCount >= 120 {
                kf.rawDepth = raw.depths
                kf.rawConf = raw.confidence

                // Multi-view geometric consistency check against previous frames with depth maps
                let nbDepths: [(kf: PureMetalMVSEngine.Keyframe, depth: [Float])] = keyframes.compactMap { prev in
                    guard let d = prev.rawDepth else { return nil }
                    return (prev, d)
                }
                let finalDepth: PureMetalMVSEngine.DepthResult
                if !nbDepths.isEmpty {
                    finalDepth = mvs.filterConsistency(
                        target: kf,
                        targetDepth: raw.depths,
                        targetConf: raw.confidence,
                        neighbors: Array(nbDepths.suffix(4)),
                        minConsistent: 1,
                        maxRelError: 0.045
                    )
                } else {
                    finalDepth = raw
                }

                if finalDepth.validPixelCount >= 80,
                   let meshData = adaptiveMesh.integrate(keyframe: kf, depth: finalDepth.depths, confidence: finalDepth.confidence) {
                    onMeshUpdated(meshData)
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

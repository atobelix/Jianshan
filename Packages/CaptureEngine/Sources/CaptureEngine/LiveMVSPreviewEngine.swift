import Foundation
import Metal
import simd
import MLX
import GeometryCore

/// Pure-vision live Streaming MVS + 7-level multi-resolution Surfel preview engine (RFC v3.0 §5.1).
/// Replaces the v0.0.3 monocular relative-depth TSDF preview with geometrically consistent multi-view
/// stereo depth and foreground carving, running strictly off the ARSession callback thread.
public final class LiveMVSPreviewEngine: @unchecked Sendable {
    /// MLX & Slang SIMD-group kernels require Apple7+ GPU (A14 Bionic / iPhone 12 and newer).
    public static let supportsApple7GPU: Bool = {
        MTLCreateSystemDefaultDevice()?.supportsFamily(.apple7) ?? false
    }()

    private let queue = DispatchQueue(label: "com.jianshan.live-mvs", qos: .userInitiated)
    private let lock = NSLock()
    private var backlog = 0
    private var stopped = false
    private var kernelReady: Bool?
    private let maxBacklog: Int
    private let targetLongSide: Int

    private var engine: StreamingMVS
    private var surfelMap: CaptureSurfelMap
    private var engineFrames: [(intrinsics: Intrinsics, viewmat: [Float])] = []
    private let onSurfels: @Sendable ([CaptureSurfelMap.Surfel], Int) -> Void

    public init(
        targetLongSide: Int = 384,
        maxBacklog: Int = 2,
        onSurfels: @escaping @Sendable ([CaptureSurfelMap.Surfel], Int) -> Void
    ) {
        self.targetLongSide = targetLongSide
        self.maxBacklog = maxBacklog
        self.onSurfels = onSurfels
        self.engine = StreamingMVS(
            parameters: .init(mvs: .mobile3DRecon(m: 4, confidenceThreshold: 0.15), lookahead: 0, fusionDelay: 0),
            retainsCloud: false
        )
        self.engine.emitsSurfels = true
        self.surfelMap = CaptureSurfelMap(finestCellMeters: 0.008, levelCount: 7, cellsPerPixel: 1.0, minCosine: 0.3, hideWhenRefinedChildren: 4, minPoints: 2)
    }

    /// Resets all accumulated surfels and StreamingMVS state for a fresh recording session.
    public func reset() {
        lock.lock()
        stopped = false
        backlog = 0
        lock.unlock()
        queue.async { [self] in
            self.engine = StreamingMVS(
                parameters: .init(mvs: .mobile3DRecon(m: 4, confidenceThreshold: 0.15), lookahead: 0, fusionDelay: 0),
                retainsCloud: false
            )
            self.engine.emitsSurfels = true
            self.surfelMap = CaptureSurfelMap(finestCellMeters: 0.008, levelCount: 7, cellsPerPixel: 1.0, minCosine: 0.3, hideWhenRefinedChildren: 4, minPoints: 2)
            self.engineFrames.removeAll()
        }
    }

    /// Submits one RGB keyframe without blocking the calling thread.
    public func submit(
        rgb: [UInt8],
        width: Int,
        height: Int,
        intrinsics: Intrinsics,
        cameraToWorld: simd_float4x4,
        sparsePoints: [SIMD3<Float>]
    ) {
        guard Self.supportsApple7GPU,
              width >= 16, height >= 16,
              rgb.count == width * height * 3 else {
            return
        }
        lock.lock()
        if stopped { lock.unlock(); return }
        let accept = backlog < maxBacklog
        if accept { backlog += 1 }
        lock.unlock()

        let viewmat = PoseConversion.viewmat(fromCameraToWorld: cameraToWorld)
        queue.async { [self] in
            if !sparsePoints.isEmpty {
                engine.addSparsePoints(sparsePoints)
            }
            guard accept else { return }
            defer {
                lock.lock()
                backlog = max(0, backlog - 1)
                lock.unlock()
            }
            lock.lock()
            let isStopped = stopped
            lock.unlock()
            if isStopped { return }

            if kernelReady == nil {
                do {
                    _ = try SlangCompiledKernel.load(name: "improved_census_transform")
                    kernelReady = true
                } catch {
                    kernelReady = false
                }
            }
            guard kernelReady == true else { return }

            let s = max(1, (max(width, height) + targetLongSide - 1) / targetLongSide)
            let image = StreamingMVS.boxDownscale(MLXArray(rgb, [height, width, 3]), factor: s)
            let sf = Float(s)
            let mvsK: Intrinsics = (fx: intrinsics.fx / sf, fy: intrinsics.fy / sf, cx: intrinsics.cx / sf, cy: intrinsics.cy / sf)
            engineFrames.append((intrinsics: mvsK, viewmat: viewmat))

            let step = engine.addFrame(image: image, viewmat: viewmat, intrinsics: mvsK)
            guard !step.positions.isEmpty else { return }

            for d in step.fusedDepths {
                let f = engineFrames[d.frame]
                surfelMap.carve(depth: d.depth, width: d.width, height: d.height, intrinsics: f.intrinsics, viewmat: f.viewmat)
            }
            let p = step.positions
            let nrm = step.normals
            let c = step.colors
            var offset = 0
            for (frame, n) in zip(step.fusedFrames, step.fusedPointCounts) where n > 0 {
                let center = FrameSubsampler.cameraCenter(viewmat: engineFrames[frame].viewmat)
                for j in offset..<(offset + n) {
                    surfelMap.insert(
                        position: SIMD3<Float>(p[j * 3], p[j * 3 + 1], p[j * 3 + 2]),
                        normal: SIMD3<Float>(nrm[j * 3], nrm[j * 3 + 1], nrm[j * 3 + 2]),
                        color: SIMD3<Float>(c[j * 3], c[j * 3 + 1], c[j * 3 + 2]),
                        pixelSize: step.pixelSizes[j],
                        cameraCenter: center,
                        frame: frame
                    )
                }
                offset += n
            }
            let snapshot = surfelMap.snapshot()
            let activeCells = surfelMap.cellCounts.reduce(0, +)
            onSurfels(snapshot, activeCells)
        }
    }

    /// Stops accepting new frames and drains in-flight GPU work so MLX is idle before offline training.
    public func stopAndDrain() {
        lock.lock()
        stopped = true
        lock.unlock()
        queue.sync {
            MLX.GPU.clearCache()
        }
    }
}

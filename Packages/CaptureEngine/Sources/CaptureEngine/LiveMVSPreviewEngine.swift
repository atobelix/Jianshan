import Foundation
import Metal
import simd
import MLX
import GeometryCore
import SpatialFusionCore

/// Pure-vision live Streaming MVS + 7-level multi-resolution Surfel & 3D Triangle Wireframe preview engine.
/// Supports both Apple7+ (StreamingMVS) and A12/A13 (multi-view point triangulation + TSDF wireframe)
/// strictly off the ARSession callback thread.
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
    private var liveTSDF = TSDFFusionEngine(voxelSize: 0.032, maxChunks: 512)
    private var lastWireframeAt: Date = .distantPast
    private var engineFrames: [(intrinsics: Intrinsics, viewmat: [Float])] = []
    private let onSurfels: @Sendable ([CaptureSurfelMap.Surfel], Int) -> Void
    private let onWireframe: @Sendable ([SIMD3<Float>]) -> Void

    public init(
        targetLongSide: Int = 384,
        maxBacklog: Int = 2,
        onSurfels: @escaping @Sendable ([CaptureSurfelMap.Surfel], Int) -> Void,
        onWireframe: @escaping @Sendable ([SIMD3<Float>]) -> Void = { _ in }
    ) {
        self.targetLongSide = targetLongSide
        self.maxBacklog = maxBacklog
        self.onSurfels = onSurfels
        self.onWireframe = onWireframe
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
            self.liveTSDF = TSDFFusionEngine(voxelSize: 0.032, maxChunks: 512)
            self.lastWireframeAt = .distantPast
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
        guard width >= 16, height >= 16,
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
            guard accept else {
                if Self.supportsApple7GPU && !sparsePoints.isEmpty {
                    engine.addSparsePoints(sparsePoints)
                }
                return
            }
            defer {
                lock.lock()
                backlog = max(0, backlog - 1)
                lock.unlock()
            }
            lock.lock()
            let isStopped = stopped
            lock.unlock()
            if isStopped { return }

            if !Self.supportsApple7GPU {
                submitCPUFallbackSurfels(
                    rgb: rgb, width: width, height: height,
                    intrinsics: intrinsics, viewmat: viewmat,
                    sparsePoints: sparsePoints
                )
                return
            }

            if !sparsePoints.isEmpty {
                engine.addSparsePoints(sparsePoints)
            }

            if kernelReady == nil {
                do {
                    _ = try SlangCompiledKernel.load(name: "improved_census_transform")
                    kernelReady = true
                } catch {
                    kernelReady = false
                }
            }
            guard kernelReady == true else {
                submitCPUFallbackSurfels(
                    rgb: rgb, width: width, height: height,
                    intrinsics: intrinsics, viewmat: viewmat,
                    sparsePoints: sparsePoints
                )
                return
            }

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
            emitWireframeIfNeeded(from: snapshot)
        }
    }

    private func emitWireframeIfNeeded(from surfels: [CaptureSurfelMap.Surfel]) {
        let now = Date()
        guard now.timeIntervalSince(lastWireframeAt) >= 0.45, surfels.count >= 16 else { return }
        lastWireframeAt = now
        let tsdf = liveTSDF
        let callback = onWireframe
        let pts: [[Double]] = surfels.prefix(1800).map { [Double($0.position.x), Double($0.position.y), Double($0.position.z)] }
        let cols: [[UInt8]] = surfels.prefix(1800).map {
            [
                UInt8(clamping: Int(($0.color.x * 255).rounded())),
                UInt8(clamping: Int(($0.color.y * 255).rounded())),
                UInt8(clamping: Int(($0.color.z * 255).rounded()))
            ]
        }
        let camPos: SIMD3<Float> = engineFrames.last.map { FrameSubsampler.cameraCenter(viewmat: $0.viewmat) } ?? .zero
        Task.detached(priority: .utility) {
            _ = await tsdf.integrate(points: pts, colors: cols, cameraPosition: camPos, frameWeight: 1.0)
            let mesh = await tsdf.extractFullTerrainMesh(minConfidenceWeight: 0.45)
            guard !mesh.triangles.isEmpty else { return }
            var lineVerts: [SIMD3<Float>] = []
            lineVerts.reserveCapacity(mesh.triangles.count * 6)
            for (i0, i1, i2) in mesh.triangles {
                guard i0 < mesh.vertices.count, i1 < mesh.vertices.count, i2 < mesh.vertices.count else { continue }
                let v0 = SIMD3<Float>(Float(mesh.vertices[i0][0]), Float(mesh.vertices[i0][1]), Float(mesh.vertices[i0][2]))
                let v1 = SIMD3<Float>(Float(mesh.vertices[i1][0]), Float(mesh.vertices[i1][1]), Float(mesh.vertices[i1][2]))
                let v2 = SIMD3<Float>(Float(mesh.vertices[i2][0]), Float(mesh.vertices[i2][1]), Float(mesh.vertices[i2][2]))
                lineVerts.append(v0); lineVerts.append(v1)
                lineVerts.append(v1); lineVerts.append(v2)
                lineVerts.append(v2); lineVerts.append(v0)
            }
            callback(lineVerts)
        }
    }

    /// Stops accepting new frames and drains in-flight GPU work so MLX is idle before offline training.
    public func stopAndDrain() {
        lock.lock()
        stopped = true
        lock.unlock()
        queue.sync {
            if Self.supportsApple7GPU {
                MLX.GPU.clearCache()
            }
        }
    }

    /// Pure-CPU/SIMD fallback for A12/A13 devices (iPhone XS Max, 11, SE2) where MLX/Slang SIMD-group
    /// kernels are unavailable: projects ARKit sparse points into the RGB frame and populates `CaptureSurfelMap`.
    private func submitCPUFallbackSurfels(
        rgb: [UInt8],
        width: Int,
        height: Int,
        intrinsics: Intrinsics,
        viewmat: [Float],
        sparsePoints: [SIMD3<Float>]
    ) {
        guard !sparsePoints.isEmpty, viewmat.count == 16, intrinsics.fx > 1 else { return }
        let camCenter = FrameSubsampler.cameraCenter(viewmat: viewmat)
        let frameIndex = engineFrames.count
        engineFrames.append((intrinsics: intrinsics, viewmat: viewmat))

        var inserted = 0
        for pt in sparsePoints {
            let cx = viewmat[0] * pt.x + viewmat[1] * pt.y + viewmat[2] * pt.z + viewmat[3]
            let cy = viewmat[4] * pt.x + viewmat[5] * pt.y + viewmat[6] * pt.z + viewmat[7]
            let cz = viewmat[8] * pt.x + viewmat[9] * pt.y + viewmat[10] * pt.z + viewmat[11]
            guard cz > 0.15, cz < 25.0 else { continue }

            let u = Int((intrinsics.fx * (cx / cz) + intrinsics.cx).rounded())
            let v = Int((intrinsics.fy * (cy / cz) + intrinsics.cy).rounded())
            guard u >= 0, u < width, v >= 0, v < height else { continue }

            let idx = (v * width + u) * 3
            let r = Float(rgb[idx]) / 255.0
            let g = Float(rgb[idx + 1]) / 255.0
            let b = Float(rgb[idx + 2]) / 255.0
            let normal = simd_normalize(camCenter - pt)
            let pixelSize = max(0.008, cz / intrinsics.fx)

            surfelMap.insert(
                position: pt,
                normal: normal,
                color: SIMD3<Float>(r, g, b),
                pixelSize: pixelSize,
                cameraCenter: camCenter,
                frame: frameIndex
            )
            inserted += 1
        }
        guard inserted > 0 else { return }
        let snapshot = surfelMap.snapshot()
        let activeCells = surfelMap.cellCounts.reduce(0, +)
        onSurfels(snapshot, activeCells)
        emitWireframeIfNeeded(from: snapshot)
    }
}

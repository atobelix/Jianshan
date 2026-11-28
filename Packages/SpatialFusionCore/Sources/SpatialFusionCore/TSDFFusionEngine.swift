import Foundation
import Metal
import simd
import JianshanDomain

/// Unified chunk-hashed TSDF fusion engine serving both live 4cm capture progress meshes
/// and offline 1.5–2.0cm high-precision reconstruction (RFC v2.0 §5.3.2, Review R3 & R4).
/// Provides mathematically identical Metal Compute and CPU reference backends.
public actor TSDFFusionEngine {
    public let store: VoxelChunkStore
    private let mesher: GlobalSurfaceNetsMesher
    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let pipelineState: MTLComputePipelineState?

    public init(voxelSize: Float = 0.04, maxChunks: Int = 4096) {
        self.store = VoxelChunkStore(voxelSize: voxelSize, maxChunks: maxChunks)
        self.mesher = GlobalSurfaceNetsMesher(store: store)
        self.device = MTLCreateSystemDefaultDevice()
        self.commandQueue = device?.makeCommandQueue()
        if let device,
           let lib = try? device.makeDefaultLibrary(bundle: Bundle.module),
           let fn = lib.makeFunction(name: "tsdf_integrate_chunks_v2") {
            self.pipelineState = try? device.makeComputePipelineState(function: fn)
        } else {
            self.pipelineState = nil
        }
    }

    public func reset() {
        store.reset()
        mesher.reset()
    }

    public func allocatedChunkCount() -> Int {
        store.allocatedChunkCount
    }

    /// Integrates one depth frame (Chunk Allocation Pass + Projective Ray-SDF Fusion Pass).
    /// Returns the number of active chunks updated.
    @discardableResult
    public func integrate(
        _ frame: FusionDepthInput,
        sampleStride: Int = 2,
        frameBaseWeight: Float = 1.0,
        preferGPU: Bool = true
    ) -> Int {
        let active = store.allocateChunks(for: frame, sampleStride: sampleStride)
        guard !active.isEmpty else { return 0 }

        let normals = Self.computeSmoothedCameraNormals(frame: frame)
        let usedGPU = preferGPU && integrateGPU(
            active: active,
            frame: frame,
            normals: normals,
            frameBaseWeight: frameBaseWeight
        )
        if !usedGPU {
            integrateCPU(
                active: active,
                frame: frame,
                normals: normals,
                frameBaseWeight: frameBaseWeight
            )
        }
        store.markDirtyWithNegativeNeighbors(active.map(\.key))
        return active.count
    }

    /// Incrementally re-meshes ONLY dirty chunks (with -x/-y/-z neighbor propagation) and returns
    /// an immutable compacted snapshot for the live Metal render thread.
    public func extractIncrementalLiveSnapshot(minConfidenceWeight: Float = 0.6) -> UnifiedLiveMeshSnapshot {
        mesher.updateDirtyChunksAndCompact(minConfidenceWeight: minConfidenceWeight)
    }

    /// Extracts the full offline 3D manifold `TerrainMesh` over all allocated chunks.
    public func extractFullTerrainMesh(minConfidenceWeight: Float = 1.5) -> TerrainMesh {
        mesher.extractFullTerrainMesh(minConfidenceWeight: minConfidenceWeight)
    }

    /// Extracts colored preview surfels for live offline progress animation.
    public func extractColoredPreviewCloud(minConfidenceWeight: Float = 1.2, maxPoints: Int = 5000) -> TerrainMesh {
        let snap = mesher.updateDirtyChunksAndCompact(minConfidenceWeight: minConfidenceWeight)
        let count = snap.positions.count
        guard count > 0 else { return TerrainMesh(vertices: [], triangles: []) }
        let strideStep = max(1, count / max(1, maxPoints))
        var verts: [[Double]] = []
        var cols: [[UInt8]] = []
        for i in stride(from: 0, to: count, by: strideStep) {
            let p = snap.positions[i]
            let c = snap.colors[i]
            verts.append([Double(p.x), Double(p.y), Double(p.z)])
            cols.append([c.x, c.y, c.z])
            if verts.count >= maxPoints { break }
        }
        return TerrainMesh(vertices: verts, triangles: [], vertexColors: cols)
    }

    // MARK: - CPU Reference Path (exact parity with TSDFProjectiveIntegrate.metal)

    private func integrateCPU(
        active: [(key: ChunkKey, slot: Int)],
        frame: FusionDepthInput,
        normals: [SIMD3<Float>],
        frameBaseWeight: Float
    ) {
        let w = frame.width, h = frame.height
        let vSize = store.voxelSize
        let sigmaBase: Float = 0.015
        let sigmaLin: Float = frame.isLiDAR ? 0.008 : 0.035
        let sigmaQuad: Float = frame.isLiDAR ? 0.002 : 0.015
        let carveScale: Float = frame.isLiDAR ? 1.0 : 0.30
        let hasRGB = frame.rgbBytes.count >= w * h * 4

        for (ck, slot) in active {
            let baseSlot = slot * VoxelChunkStore.voxelsPerChunk
            let ox = Int32(ck.cx) * 8
            let oy = Int32(ck.cy) * 8
            let oz = Int32(ck.cz) * 8

            for localIdx in 0..<VoxelChunkStore.voxelsPerChunk {
                let lx = Int32(localIdx & 7)
                let ly = Int32((localIdx >> 3) & 7)
                let lz = Int32((localIdx >> 6) & 7)

                let worldPos = SIMD3<Float>(
                    (Float(ox + lx) + 0.5) * vSize,
                    (Float(oy + ly) + 0.5) * vSize,
                    (Float(oz + lz) + 0.5) * vSize
                )
                let camH = frame.worldToCam * SIMD4<Float>(worldPos.x, worldPos.y, worldPos.z, 1.0)
                let voxelZ = -camH.z
                guard voxelZ >= 0.22 && voxelZ <= 7.5 else { continue }

                let u = Int((camH.x * frame.fx / voxelZ + frame.cx).rounded())
                let v = Int((-camH.y * frame.fy / voxelZ + frame.cy).rounded())
                guard u >= 1 && u < w - 1 && v >= 1 && v < h - 1 else { continue }

                let pixIdx = v * w + u
                let measuredZ = frame.depths[pixIdx]
                guard measuredZ.isFinite && measuredZ > 0.22 && measuredZ < 7.5 else { continue }
                let pixelConf = pixIdx < frame.confidence.count ? frame.confidence[pixIdx] : 1.0
                guard pixelConf >= 0.15 else { continue }

                let camRay = SIMD3<Float>(camH.x, camH.y, camH.z)
                let voxelRayDist = simd_length(camRay)
                let rayScale = voxelRayDist / max(voxelZ, 1e-4)
                let sdf = (measuredZ * rayScale) - voxelRayDist

                let sigmaZ = max(sigmaBase, sigmaLin * measuredZ + sigmaQuad * measuredZ * measuredZ)
                let trunc = max(3.0 * vSize, 2.5 * sigmaZ)
                guard sdf >= -trunc else { continue }

                let viewDir = simd_normalize(camRay)
                let surfNormal = normals[pixIdx]
                let nLen = simd_length(surfNormal)
                let cosInc = nLen > 1e-3 ? abs(simd_dot(surfNormal / nLen, -viewDir)) : 1.0
                guard cosInc >= 0.22 else { continue }

                let invVarW = 1.0 / max(sigmaZ * sigmaZ * 100.0, 0.04)
                var obsW = frameBaseWeight * pixelConf * (cosInc * cosInc) * invVarW

                if sdf > trunc {
                    guard pixelConf >= 0.72 else { continue }
                    obsW *= carveScale
                }

                let normTSDF = simd_clamp(sdf / trunc, -1.0, 1.0)
                let idx = baseSlot + localIdx
                var vox = store.pool[idx]
                let newW = min(vox.weight + obsW, 128.0)
                vox.tsdf = (vox.tsdf * vox.weight + normTSDF * obsW) / max(newW, 1e-5)
                vox.weight = newW
                if hasRGB && abs(sdf) <= vSize * 1.5 {
                    let rIdx = pixIdx * 4
                    vox.color565 = VoxelCell12B.packRGB565(
                        frame.rgbBytes[rIdx],
                        frame.rgbBytes[rIdx + 1],
                        frame.rgbBytes[rIdx + 2]
                    )
                }
                store.pool[idx] = vox
            }
        }
    }

    // MARK: - Metal Compute Path

    private struct TSDFParamsGPU {
        var worldToCam: simd_float4x4
        var intrinsics: SIMD4<Float>
        var camPosWorld: SIMD3<Float>
        var voxelSize: Float
        var sigmaBase: Float
        var sigmaLin: Float
        var sigmaQuad: Float
        var carveWeightScale: Float
        var depthSize: SIMD2<UInt32>
        var frameBaseWeight: Float
        var hasRGB: UInt32
    }

    private func integrateGPU(
        active: [(key: ChunkKey, slot: Int)],
        frame: FusionDepthInput,
        normals: [SIMD3<Float>],
        frameBaseWeight: Float
    ) -> Bool {
        guard let device, let commandQueue, let pipelineState, !store.pool.isEmpty else { return false }
        let poolBytes = store.pool.count * MemoryLayout<VoxelCell12B>.stride
        guard let poolBuf = device.makeBuffer(bytes: store.pool, length: poolBytes, options: .storageModeShared) else { return false }

        let coords = active.map { SIMD3<Int32>(Int32($0.key.cx), Int32($0.key.cy), Int32($0.key.cz)) }
        let slots = active.map { UInt32($0.slot) }
        let confs = frame.confidence.count == frame.depths.count ? frame.confidence : [Float](repeating: 1.0, count: frame.depths.count)
        let hasRGB: UInt32 = frame.rgbBytes.count >= frame.depths.count * 4 ? 1 : 0
        let rgbPayload = hasRGB == 1 ? frame.rgbBytes : [UInt8](repeating: 150, count: 4)

        guard let coordBuf = device.makeBuffer(bytes: coords, length: coords.count * MemoryLayout<SIMD3<Int32>>.stride, options: .storageModeShared),
              let slotBuf = device.makeBuffer(bytes: slots, length: slots.count * MemoryLayout<UInt32>.stride, options: .storageModeShared),
              let depthBuf = device.makeBuffer(bytes: frame.depths, length: frame.depths.count * MemoryLayout<Float>.stride, options: .storageModeShared),
              let confBuf = device.makeBuffer(bytes: confs, length: confs.count * MemoryLayout<Float>.stride, options: .storageModeShared),
              let normBuf = device.makeBuffer(bytes: normals, length: normals.count * MemoryLayout<SIMD3<Float>>.stride, options: .storageModeShared),
              let rgbBuf = device.makeBuffer(bytes: rgbPayload, length: rgbPayload.count, options: .storageModeShared) else {
            return false
        }

        let camPos = SIMD3<Float>(frame.camToWorld.columns.3.x, frame.camToWorld.columns.3.y, frame.camToWorld.columns.3.z)
        var params = TSDFParamsGPU(
            worldToCam: frame.worldToCam,
            intrinsics: SIMD4<Float>(frame.fx, frame.fy, frame.cx, frame.cy),
            camPosWorld: camPos,
            voxelSize: store.voxelSize,
            sigmaBase: 0.015,
            sigmaLin: frame.isLiDAR ? 0.008 : 0.035,
            sigmaQuad: frame.isLiDAR ? 0.002 : 0.015,
            carveWeightScale: frame.isLiDAR ? 1.0 : 0.30,
            depthSize: SIMD2<UInt32>(UInt32(frame.width), UInt32(frame.height)),
            frameBaseWeight: frameBaseWeight,
            hasRGB: hasRGB
        )

        guard let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else { return false }
        enc.setComputePipelineState(pipelineState)
        enc.setBuffer(poolBuf, offset: 0, index: 0)
        enc.setBuffer(coordBuf, offset: 0, index: 1)
        enc.setBuffer(slotBuf, offset: 0, index: 2)
        enc.setBytes(&params, length: MemoryLayout<TSDFParamsGPU>.stride, index: 3)
        enc.setBuffer(depthBuf, offset: 0, index: 4)
        enc.setBuffer(confBuf, offset: 0, index: 5)
        enc.setBuffer(normBuf, offset: 0, index: 6)
        enc.setBuffer(rgbBuf, offset: 0, index: 7)

        let tg = MTLSize(width: 64, height: 1, depth: 1)
        let grid = MTLSize(width: 512, height: active.count, depth: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { return false }

        let ptr = poolBuf.contents().bindMemory(to: VoxelCell12B.self, capacity: store.pool.count)
        store.pool = Array(UnsafeBufferPointer(start: ptr, count: store.pool.count))
        return true
    }

    /// Computes camera-space surface normals after 3x3 depth smoothing (Review Item R3-④).
    public static func computeSmoothedCameraNormals(frame: FusionDepthInput) -> [SIMD3<Float>] {
        let w = frame.width, h = frame.height
        let count = w * h
        var smooth = frame.depths
        for y in 1..<(h - 1) {
            for x in 1..<(w - 1) {
                let c = frame.depths[y * w + x]
                guard c > 0.22 else { continue }
                var sum: Float = 0, n: Float = 0
                for dy in -1...1 {
                    for dx in -1...1 {
                        let v = frame.depths[(y + dy) * w + (x + dx)]
                        if v > 0.22 && abs(v - c) < 0.08 * c {
                            sum += v; n += 1
                        }
                    }
                }
                if n > 0 { smooth[y * w + x] = sum / n }
            }
        }

        var normals = [SIMD3<Float>](repeating: SIMD3<Float>(0, 0, 1), count: count)
        let invFx = 1.0 / max(frame.fx, 1.0)
        let invFy = 1.0 / max(frame.fy, 1.0)
        for y in 1..<(h - 1) {
            for x in 1..<(w - 1) {
                let z = smooth[y * w + x]
                let zL = smooth[y * w + (x - 1)], zR = smooth[y * w + (x + 1)]
                let zU = smooth[(y - 1) * w + x], zD = smooth[(y + 1) * w + x]
                guard z > 0.22, zL > 0.22, zR > 0.22, zU > 0.22, zD > 0.22 else { continue }

                let pL = SIMD3<Float>((Float(x - 1) - frame.cx) * zL * invFx, -(Float(y) - frame.cy) * zL * invFy, -zL)
                let pR = SIMD3<Float>((Float(x + 1) - frame.cx) * zR * invFx, -(Float(y) - frame.cy) * zR * invFy, -zR)
                let pU = SIMD3<Float>((Float(x) - frame.cx) * zU * invFx, -(Float(y - 1) - frame.cy) * zU * invFy, -zU)
                let pD = SIMD3<Float>((Float(x) - frame.cx) * zD * invFx, -(Float(y + 1) - frame.cy) * zD * invFy, -zD)
                let n = simd_cross(pR - pL, pU - pD)
                let len = simd_length(n)
                if len > 1e-6 {
                    normals[y * w + x] = n / len
                }
            }
        }
        return normals
    }
}

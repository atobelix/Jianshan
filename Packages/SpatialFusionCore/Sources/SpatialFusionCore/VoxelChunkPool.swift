import Foundation
import Metal
import simd
import JianshanDomain

/// 8x8x8 spatial chunk coordinate.
public struct ChunkKey: Hashable, Sendable {
    public let cx: Int16
    public let cy: Int16
    public let cz: Int16

    public init(_ cx: Int16, _ cy: Int16, _ cz: Int16) {
        self.cx = cx
        self.cy = cy
        self.cz = cz
    }
}

/// Global integer voxel/cell coordinate used for crack-free cross-chunk Surface Nets vertex keying.
public struct GlobalCellKey: Hashable, Sendable {
    public let gx: Int32
    public let gy: Int32
    public let gz: Int32

    public init(_ gx: Int32, _ gy: Int32, _ gz: Int32) {
        self.gx = gx
        self.gy = gy
        self.gz = gz
    }
}

/// 12-byte FP32 voxel layout shared identically by Metal Compute and CPU reference paths (RFC v2.0 §5.3.1, Review R3-③).
public struct VoxelCell12B: Sendable {
    public var tsdf: Float
    public var weight: Float
    public var normalOct: UInt16
    public var color565: UInt16

    public init(tsdf: Float = 1.0, weight: Float = 0.0, normalOct: UInt16 = 0, color565: UInt16 = 0x94B2) {
        self.tsdf = tsdf
        self.weight = weight
        self.normalOct = normalOct
        self.color565 = color565
    }

    public static func packRGB565(_ r: UInt8, _ g: UInt8, _ b: UInt8) -> UInt16 {
        let r5 = UInt16(r >> 3)
        let g6 = UInt16(g >> 2)
        let b5 = UInt16(b >> 3)
        return (r5 << 11) | (g6 << 5) | b5
    }

    public static func unpackRGB565(_ c: UInt16) -> SIMD3<UInt8> {
        let r = UInt8(((c >> 11) & 0x1F) * 255 / 31)
        let g = UInt8(((c >> 5) & 0x3F) * 255 / 63)
        let b = UInt8((c & 0x1F) * 255 / 31)
        return SIMD3<UInt8>(r, g, b)
    }
}

/// Depth + confidence frame consumed by `SpatialFusionCore` (both live 4cm and offline 1.5–2.0cm).
public struct FusionDepthInput: Sendable {
    public let width: Int
    public let height: Int
    public let depths: [Float]
    public let confidence: [Float]
    public let rgbBytes: [UInt8]
    public let camToWorld: simd_float4x4
    public let worldToCam: simd_float4x4
    public let fx: Float
    public let fy: Float
    public let cx: Float
    public let cy: Float
    public let isLiDAR: Bool

    public init(
        width: Int,
        height: Int,
        depths: [Float],
        confidence: [Float],
        rgbBytes: [UInt8],
        camToWorld: simd_float4x4,
        fx: Float,
        fy: Float,
        cx: Float,
        cy: Float,
        isLiDAR: Bool = false
    ) {
        self.width = width
        self.height = height
        self.depths = depths
        self.confidence = confidence
        self.rgbBytes = rgbBytes
        self.camToWorld = camToWorld
        self.worldToCam = camToWorld.inverse
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.isLiDAR = isLiDAR
    }
}

/// Immutable compacted 3D mesh snapshot safe to publish directly to the Metal render thread.
public struct UnifiedLiveMeshSnapshot: Sendable {
    public let positions: [SIMD3<Float>]
    public let confidences: [Float]
    public let colors: [SIMD3<UInt8>]
    public let indices: [UInt32]
    public let activeChunkCount: Int

    public init(
        positions: [SIMD3<Float>] = [],
        confidences: [Float] = [],
        colors: [SIMD3<UInt8>] = [],
        indices: [UInt32] = [],
        activeChunkCount: Int = 0
    ) {
        self.positions = positions
        self.confidences = confidences
        self.colors = colors
        self.indices = indices
        self.activeChunkCount = activeChunkCount
    }
}

/// Internal chunk store owned exclusively by `actor TSDFFusionEngine` (Review A5/B1/B2/B5/C8).
/// - Backed by a resident `.storageModeShared` `MTLBuffer` on Apple Silicon (zero per-frame full-pool CPU<->GPU copy!).
/// - Implements real LRU chunk eviction when `maxChunks` is reached.
/// - Uses `0.8 * voxelSize` ray-march step and rejects out-of-range chunk coordinates instead of clamping.
internal final class VoxelChunkStore {
    static let chunkSide = 8
    static let voxelsPerChunk = 512
    static let minDepthMeters: Float = 0.22
    static let maxDepthMeters: Float = 7.5

    let voxelSize: Float
    let maxChunks: Int

    private var keyToSlot: [ChunkKey: Int] = [:]
    private var slotToKey: [ChunkKey] = []
    private var lastTouched: [UInt32] = []
    private var dirtyChunks: Set<ChunkKey> = []
    private var evictedChunks: Set<ChunkKey> = []
    private var frameStamp: UInt32 = 0

    // Resident shared Metal buffer (zero-copy CPU+GPU unified memory) or CPU fallback array
    private let device: MTLDevice?
    private var residentBuffer: MTLBuffer?
    private var capacityChunks: Int = 0
    private var cpuFallbackPool: [VoxelCell12B] = []

    init(voxelSize: Float, maxChunks: Int, device: MTLDevice? = MTLCreateSystemDefaultDevice()) {
        self.voxelSize = max(0.01, voxelSize)
        self.maxChunks = max(16, maxChunks)
        self.device = device
    }

    var allocatedChunkCount: Int { slotToKey.count }

    var metalBuffer: MTLBuffer? { residentBuffer }

    func reset() {
        keyToSlot.removeAll(keepingCapacity: false)
        slotToKey.removeAll(keepingCapacity: false)
        lastTouched.removeAll(keepingCapacity: false)
        dirtyChunks.removeAll(keepingCapacity: false)
        evictedChunks.removeAll(keepingCapacity: false)
        residentBuffer = nil
        capacityChunks = 0
        cpuFallbackPool.removeAll(keepingCapacity: false)
        frameStamp = 0
    }

    private func ensureCapacity(chunks needed: Int) {
        guard needed > capacityChunks else { return }
        let newCap = min(maxChunks, max(needed, max(64, capacityChunks * 2)))
        let voxelCount = newCap * Self.voxelsPerChunk

        if let device {
            let bytes = voxelCount * MemoryLayout<VoxelCell12B>.stride
            if let newBuf = device.makeBuffer(length: bytes, options: .storageModeShared) {
                let dst = newBuf.contents().bindMemory(to: VoxelCell12B.self, capacity: voxelCount)
                if let oldBuf = residentBuffer, capacityChunks > 0 {
                    let oldVoxels = capacityChunks * Self.voxelsPerChunk
                    let src = oldBuf.contents().bindMemory(to: VoxelCell12B.self, capacity: oldVoxels)
                    dst.update(from: src, count: oldVoxels)
                    for i in oldVoxels..<voxelCount { dst[i] = VoxelCell12B() }
                } else {
                    for i in 0..<voxelCount { dst[i] = VoxelCell12B() }
                }
                residentBuffer = newBuf
                capacityChunks = newCap
                return
            }
        }
        // CPU-only fallback (e.g. headless Simulator)
        let oldCount = cpuFallbackPool.count
        if voxelCount > oldCount {
            cpuFallbackPool.append(contentsOf: repeatElement(VoxelCell12B(), count: voxelCount - oldCount))
        }
        capacityChunks = newCap
    }

    @inline(__always)
    func withMutableVoxelPointer<R>(_ body: (UnsafeMutablePointer<VoxelCell12B>) -> R) -> R {
        if let buf = residentBuffer {
            let ptr = buf.contents().bindMemory(to: VoxelCell12B.self, capacity: capacityChunks * Self.voxelsPerChunk)
            return body(ptr)
        } else {
            return cpuFallbackPool.withUnsafeMutableBufferPointer { buf in
                body(buf.baseAddress!)
            }
        }
    }

    @inline(__always)
    func voxel(gx: Int32, gy: Int32, gz: Int32) -> VoxelCell12B? {
        let cxInt = gx >= 0 ? (gx >> 3) : ((gx - 7) / 8)
        let cyInt = gy >= 0 ? (gy >> 3) : ((gy - 7) / 8)
        let czInt = gz >= 0 ? (gz >> 3) : ((gz - 7) / 8)
        guard abs(cxInt) < 16000, abs(cyInt) < 16000, abs(czInt) < 16000 else { return nil }
        let cx = Int16(cxInt), cy = Int16(cyInt), cz = Int16(czInt)
        guard let slot = keyToSlot[ChunkKey(cx, cy, cz)] else { return nil }
        let lx = Int(gx - Int32(cx) * 8)
        let ly = Int(gy - Int32(cy) * 8)
        let lz = Int(gz - Int32(cz) * 8)
        let idx = slot * Self.voxelsPerChunk + lx + (ly << 3) + (lz << 6)
        if let buf = residentBuffer {
            return buf.contents().bindMemory(to: VoxelCell12B.self, capacity: capacityChunks * Self.voxelsPerChunk)[idx]
        }
        return idx < cpuFallbackPool.count ? cpuFallbackPool[idx] : nil
    }

    /// Pass A: Chunk Allocation Pass with exact `0.8 * voxelSize` march step, out-of-range rejection, and real LRU eviction.
    func allocateChunks(for frame: FusionDepthInput, sampleStride: Int = 2) -> [(key: ChunkKey, slot: Int)] {
        frameStamp &+= 1
        let w = frame.width, h = frame.height
        guard w > 4, h > 4, frame.depths.count == w * h else { return [] }

        let camPos = SIMD3<Float>(frame.camToWorld.columns.3.x, frame.camToWorld.columns.3.y, frame.camToWorld.columns.3.z)
        let invChunk = 1.0 / (voxelSize * Float(Self.chunkSide))
        let step = max(1, sampleStride)
        let sigmaLin: Float = frame.isLiDAR ? 0.008 : 0.035
        let sigmaQuad: Float = frame.isLiDAR ? 0.002 : 0.015

        var touched = Set<ChunkKey>()
        touched.reserveCapacity(128)

        for py in stride(from: 2, to: h - 2, by: step) {
            for px in stride(from: 2, to: w - 2, by: step) {
                let idx = py * w + px
                let z = frame.depths[idx]
                guard z.isFinite && z > Self.minDepthMeters && z < Self.maxDepthMeters else { continue }
                let conf = idx < frame.confidence.count ? frame.confidence[idx] : 1.0
                guard conf >= 0.15 else { continue }

                let xCam = (Float(px) - frame.cx) * z / frame.fx
                let yCam = -(Float(py) - frame.cy) * z / frame.fy
                let surfH = frame.camToWorld * SIMD4<Float>(xCam, yCam, -z, 1.0)
                let surf = SIMD3<Float>(surfH.x, surfH.y, surfH.z)
                let ray = surf - camPos
                let rayLen = simd_length(ray)
                guard rayLen > 0.2 else { continue }
                let dir = ray / rayLen

                let sigmaZ = max(0.015, sigmaLin * z + sigmaQuad * z * z)
                let trunc = max(3.0 * voxelSize, 2.5 * sigmaZ)
                let marchStep = max(voxelSize * 0.8, trunc * 0.25)

                var offset = -trunc
                while offset <= trunc {
                    let p = surf + dir * offset
                    let cxi = Int(floor(p.x * invChunk))
                    let cyi = Int(floor(p.y * invChunk))
                    let czi = Int(floor(p.z * invChunk))
                    if abs(cxi) < 16000 && abs(cyi) < 16000 && abs(czi) < 16000 {
                        touched.insert(ChunkKey(Int16(cxi), Int16(cyi), Int16(czi)))
                    }
                    offset += marchStep
                }
            }
        }

        // Include existing chunks projecting inside camera frustum
        let chunkWorld = voxelSize * Float(Self.chunkSide)
        for existingKey in slotToKey {
            let center = SIMD3<Float>(
                (Float(existingKey.cx) + 0.5) * chunkWorld,
                (Float(existingKey.cy) + 0.5) * chunkWorld,
                (Float(existingKey.cz) + 0.5) * chunkWorld
            )
            let camH = frame.worldToCam * SIMD4<Float>(center.x, center.y, center.z, 1.0)
            let cz = -camH.z
            guard cz > 0.1 && cz < 8.0 else { continue }
            let u = camH.x * frame.fx / cz + frame.cx
            let v = -camH.y * frame.fy / cz + frame.cy
            let margin = chunkWorld * max(frame.fx, frame.fy) / max(cz, 0.25)
            if u >= -margin && u <= Float(w) + margin && v >= -margin && v <= Float(h) + margin {
                touched.insert(existingKey)
            }
        }

        var active: [(ChunkKey, Int)] = []
        active.reserveCapacity(touched.count)
        var evictedCount = 0

        for key in touched {
            if let existing = keyToSlot[key] {
                lastTouched[existing] = frameStamp
                active.append((key, existing))
            } else if slotToKey.count < maxChunks {
                let newSlot = slotToKey.count
                ensureCapacity(chunks: newSlot + 1)
                keyToSlot[key] = newSlot
                slotToKey.append(key)
                lastTouched.append(frameStamp)
                active.append((key, newSlot))
            } else {
                // Real LRU eviction: recycle the oldest untouched chunk not in `touched` (Review B2)
                var victimSlot = -1
                var oldestStamp = UInt32.max
                for s in 0..<slotToKey.count {
                    let candidateKey = slotToKey[s]
                    if touched.contains(candidateKey) { continue }
                    if lastTouched[s] < oldestStamp {
                        oldestStamp = lastTouched[s]
                        victimSlot = s
                    }
                }
                guard victimSlot >= 0 else { continue }
                let oldKey = slotToKey[victimSlot]
                keyToSlot.removeValue(forKey: oldKey)
                evictedChunks.insert(oldKey)
                keyToSlot[key] = victimSlot
                slotToKey[victimSlot] = key
                lastTouched[victimSlot] = frameStamp
                withMutableVoxelPointer { ptr in
                    let base = victimSlot * Self.voxelsPerChunk
                    for i in 0..<Self.voxelsPerChunk { ptr[base + i] = VoxelCell12B() }
                }
                active.append((key, victimSlot))
                evictedCount += 1
            }
        }
        if evictedCount > 0 {
            JianshanLog.reconstruction.info("VoxelChunkStore LRU recycled \(evictedCount) stale chunk(s) at maxChunks=\(self.maxChunks)")
        }
        return active
    }

    func markDirtyWithNegativeNeighbors(_ keys: [ChunkKey]) {
        for k in keys {
            dirtyChunks.insert(k)
            for dx: Int16 in -1...0 {
                for dy: Int16 in -1...0 {
                    for dz: Int16 in -1...0 {
                        if dx == 0 && dy == 0 && dz == 0 { continue }
                        let nb = ChunkKey(k.cx &+ dx, k.cy &+ dy, k.cz &+ dz)
                        if keyToSlot[nb] != nil { dirtyChunks.insert(nb) }
                    }
                }
            }
        }
    }

    func consumeDirtyAndEvicted() -> (dirty: [ChunkKey], evicted: [ChunkKey]) {
        let d = Array(dirtyChunks)
        let e = Array(evictedChunks)
        dirtyChunks.removeAll(keepingCapacity: true)
        evictedChunks.removeAll(keepingCapacity: true)
        return (d, e)
    }

    func allChunkKeys() -> [ChunkKey] { slotToKey }
}

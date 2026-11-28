import Foundation
import simd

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
/// Avoids Float16 accumulation stagnation when weights grow above 32.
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

/// Actor-owned contiguous chunk storage for 8x8x8 12-byte voxels (RFC v2.0 §5.3.1, Review I).
/// No raw pointers ever escape this actor.
public final class VoxelChunkStore: @unchecked Sendable {
    public static let chunkSide = 8
    public static let voxelsPerChunk = 512

    public let voxelSize: Float
    public let maxChunks: Int

    private var keyToSlot: [ChunkKey: Int] = [:]
    private var slotToKey: [ChunkKey] = []
    private var lastTouched: [UInt32] = []
    public var pool: [VoxelCell12B] = []
    private var dirtyChunks: Set<ChunkKey> = []
    private var frameStamp: UInt32 = 0

    public init(voxelSize: Float, maxChunks: Int) {
        self.voxelSize = max(0.01, voxelSize)
        self.maxChunks = max(16, maxChunks)
    }

    public var allocatedChunkCount: Int { slotToKey.count }

    public func reset() {
        keyToSlot.removeAll(keepingCapacity: false)
        slotToKey.removeAll(keepingCapacity: false)
        lastTouched.removeAll(keepingCapacity: false)
        pool.removeAll(keepingCapacity: false)
        dirtyChunks.removeAll(keepingCapacity: false)
        frameStamp = 0
    }

    public func slot(for key: ChunkKey) -> Int? {
        keyToSlot[key]
    }

    /// Pass A: Chunk Allocation Pass — allocates 8x8x8 chunks intersected by observed depth rays within ±trunc(z).
    public func allocateChunks(for frame: FusionDepthInput, sampleStride: Int = 2) -> [(key: ChunkKey, slot: Int)] {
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
                guard z.isFinite && z > 0.22 && z < 7.5 else { continue }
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
                let marchStep = max(voxelSize * 2.0, trunc * 0.5)

                var offset = -trunc
                while offset <= trunc {
                    let p = surf + dir * offset
                    let ck = ChunkKey(
                        Int16(clamping: Int(floor(p.x * invChunk))),
                        Int16(clamping: Int(floor(p.y * invChunk))),
                        Int16(clamping: Int(floor(p.z * invChunk)))
                    )
                    touched.insert(ck)
                    offset += marchStep
                }
            }
        }

        // Also include existing chunks whose centers project inside this camera frustum for projective updates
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
        for key in touched {
            if let existing = keyToSlot[key] {
                lastTouched[existing] = frameStamp
                active.append((key, existing))
            } else if slotToKey.count < maxChunks {
                let newSlot = slotToKey.count
                keyToSlot[key] = newSlot
                slotToKey.append(key)
                lastTouched.append(frameStamp)
                pool.append(contentsOf: repeatElement(VoxelCell12B(), count: Self.voxelsPerChunk))
                active.append((key, newSlot))
            }
        }
        return active
    }

    /// Marks updated chunks AND their -x/-y/-z negative neighbors dirty so cross-chunk Surface Nets
    /// faces stay strictly watertight (RFC v2.0 §5.1.2, Review Item E).
    public func markDirtyWithNegativeNeighbors(_ keys: [ChunkKey]) {
        for k in keys {
            dirtyChunks.insert(k)
            for dx: Int16 in -1...0 {
                for dy: Int16 in -1...0 {
                    for dz: Int16 in -1...0 {
                        if dx == 0 && dy == 0 && dz == 0 { continue }
                        let nb = ChunkKey(k.cx &+ dx, k.cy &+ dy, k.cz &+ dz)
                        if keyToSlot[nb] != nil {
                            dirtyChunks.insert(nb)
                        }
                    }
                }
            }
        }
    }

    public func consumeDirtyChunks() -> [ChunkKey] {
        let list = Array(dirtyChunks)
        dirtyChunks.removeAll(keepingCapacity: true)
        return list
    }

    public func allChunkKeys() -> [ChunkKey] {
        slotToKey
    }

    @inline(__always)
    public func voxel(gx: Int32, gy: Int32, gz: Int32) -> VoxelCell12B? {
        let cx = Int16(clamping: gx >= 0 ? (gx >> 3) : ((gx - 7) / 8))
        let cy = Int16(clamping: gy >= 0 ? (gy >> 3) : ((gy - 7) / 8))
        let cz = Int16(clamping: gz >= 0 ? (gz >> 3) : ((gz - 7) / 8))
        guard let slot = keyToSlot[ChunkKey(cx, cy, cz)] else { return nil }
        let lx = Int(gx - Int32(cx) * 8)
        let ly = Int(gy - Int32(cy) * 8)
        let lz = Int(gz - Int32(cz) * 8)
        let localIdx = lx + (ly << 3) + (lz << 6)
        return pool[slot * Self.voxelsPerChunk + localIdx]
    }
}

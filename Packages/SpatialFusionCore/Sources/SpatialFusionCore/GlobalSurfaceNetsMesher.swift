import Foundation
import simd
import JianshanDomain

/// Crack-free incremental Surface Nets mesher keyed by `GlobalCellKey` (RFC v2.0 §5.1.2, Review A8/B3/E).
/// Owned internally by `actor TSDFFusionEngine`.
internal final class GlobalSurfaceNetsMesher {
    private struct CellVertex {
        let position: SIMD3<Float>
        let confidence: Float
        let color: SIMD3<UInt8>
    }

    private struct ChunkSurfaceCache {
        var vertices: [GlobalCellKey: CellVertex]
        var triangles: [(GlobalCellKey, GlobalCellKey, GlobalCellKey)]
    }

    private let store: VoxelChunkStore
    private var chunkCaches: [ChunkKey: ChunkSurfaceCache] = [:]

    private static let cornerOffsets: [(Int32, Int32, Int32)] = [
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
        (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)
    ]
    private static let cubeEdges: [(Int, Int)] = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]

    init(store: VoxelChunkStore) {
        self.store = store
    }

    func reset() {
        chunkCaches.removeAll(keepingCapacity: false)
    }

    /// Re-extracts ONLY dirty chunks (dropping any LRU-evicted chunks) and compacts all chunks.
    func updateDirtyChunksAndCompact(minConfidenceWeight: Float) -> UnifiedLiveMeshSnapshot {
        let (dirty, evicted) = store.consumeDirtyAndEvicted()
        for ev in evicted { chunkCaches.removeValue(forKey: ev) }
        for ck in dirty {
            chunkCaches[ck] = extractChunk(ck, minWeight: minConfidenceWeight)
        }
        return compactAllChunks()
    }

    /// Read-only preview cloud sampling directly from store chunks WITHOUT consuming `dirtyChunks` (Review A8).
    func sampleReadOnlyPreviewCloud(minConfidenceWeight: Float, maxPoints: Int) -> TerrainMesh {
        let keys = store.allChunkKeys()
        guard !keys.isEmpty else { return TerrainMesh(vertices: [], triangles: []) }
        let vSize = store.voxelSize
        var verts: [[Double]] = []
        var cols: [[UInt8]] = []
        verts.reserveCapacity(min(maxPoints, 5000))
        cols.reserveCapacity(min(maxPoints, 5000))

        for ck in keys {
            let ox = Int32(ck.cx) * 8, oy = Int32(ck.cy) * 8, oz = Int32(ck.cz) * 8
            for lz: Int32 in stride(from: 0, to: 8, by: 2) {
                for ly: Int32 in stride(from: 0, to: 8, by: 2) {
                    for lx: Int32 in stride(from: 0, to: 8, by: 2) {
                        guard let v = store.voxel(gx: ox + lx, gy: oy + ly, gz: oz + lz),
                              v.weight >= minConfidenceWeight, abs(v.tsdf) <= 0.35 else { continue }
                        verts.append([
                            (Double(ox + lx) + 0.5) * Double(vSize),
                            (Double(oy + ly) + 0.5) * Double(vSize),
                            (Double(oz + lz) + 0.5) * Double(vSize)
                        ])
                        let c = VoxelCell12B.unpackRGB565(v.color565)
                        cols.append([c.x, c.y, c.z])
                        if verts.count >= maxPoints {
                            return TerrainMesh(vertices: verts, triangles: [], vertexColors: cols)
                        }
                    }
                }
            }
        }
        return TerrainMesh(vertices: verts, triangles: [], vertexColors: cols)
    }

    /// Full extraction across all allocated chunks for offline high-precision output.
    func extractFullTerrainMesh(minConfidenceWeight: Float) -> TerrainMesh {
        chunkCaches.removeAll(keepingCapacity: true)
        for ck in store.allChunkKeys() {
            chunkCaches[ck] = extractChunk(ck, minWeight: minConfidenceWeight)
        }
        let snap = compactAllChunks()
        let verts = snap.positions.map { [Double($0.x), Double($0.y), Double($0.z)] }
        let cols = snap.colors.map { [$0.x, $0.y, $0.z] }
        var tris: [(Int, Int, Int)] = []
        tris.reserveCapacity(snap.indices.count / 3)
        for i in stride(from: 0, to: snap.indices.count - 2, by: 3) {
            tris.append((Int(snap.indices[i]), Int(snap.indices[i + 1]), Int(snap.indices[i + 2])))
        }
        return TerrainMesh(vertices: verts, triangles: tris, vertexColors: cols)
    }

    private func extractChunk(_ ck: ChunkKey, minWeight: Float) -> ChunkSurfaceCache {
        let ox = Int32(ck.cx) * 8
        let oy = Int32(ck.cy) * 8
        let oz = Int32(ck.cz) * 8
        let vSize = store.voxelSize

        var verts: [GlobalCellKey: CellVertex] = [:]
        var tris: [(GlobalCellKey, GlobalCellKey, GlobalCellKey)] = []

        // 1. Place one Surface Nets vertex per sign-changing cell owned by this chunk
        for lz: Int32 in 0..<8 {
            for ly: Int32 in 0..<8 {
                for lx: Int32 in 0..<8 {
                    let gx = ox + lx, gy = oy + ly, gz = oz + lz
                    var vals = [Float](repeating: 1.0, count: 8)
                    var validMask: UInt8 = 0
                    var valid = 0
                    var hasNeg = false
                    var hasPos = false
                    var wSum: Float = 0
                    var rgbSum = SIMD3<Float>.zero
                    var rgbCount: Float = 0

                    for (ci, off) in Self.cornerOffsets.enumerated() {
                        guard let v = store.voxel(gx: gx + off.0, gy: gy + off.1, gz: gz + off.2),
                              v.weight >= minWeight else { continue }
                        vals[ci] = v.tsdf
                        validMask |= (1 << UInt8(ci))
                        valid += 1
                        wSum += v.weight
                        if v.tsdf < 0 { hasNeg = true } else { hasPos = true }
                        let rgb = VoxelCell12B.unpackRGB565(v.color565)
                        rgbSum += SIMD3<Float>(Float(rgb.x), Float(rgb.y), Float(rgb.z))
                        rgbCount += 1
                    }
                    // Symmetric validity requirement: >= 2 valid corners with sign change AND crossings
                    // computed strictly on edges where BOTH corners are observed (prevents phantom shards).
                    guard valid >= 2 && hasNeg && hasPos else { continue }

                    var posSum = SIMD3<Float>.zero
                    var crossings = 0
                    for (e0, e1) in Self.cubeEdges {
                        let bit0: UInt8 = 1 << UInt8(e0)
                        let bit1: UInt8 = 1 << UInt8(e1)
                        guard (validMask & bit0) != 0 && (validMask & bit1) != 0 else { continue }
                        let d0 = vals[e0], d1 = vals[e1]
                        if (d0 < 0 && d1 >= 0) || (d0 >= 0 && d1 < 0) {
                            let t = simd_clamp(d0 / (d0 - d1), 0.0, 1.0)
                            let c0 = Self.cornerOffsets[e0], c1 = Self.cornerOffsets[e1]
                            let p0 = SIMD3<Float>(Float(gx + c0.0) + 0.5, Float(gy + c0.1) + 0.5, Float(gz + c0.2) + 0.5)
                            let p1 = SIMD3<Float>(Float(gx + c1.0) + 0.5, Float(gy + c1.1) + 0.5, Float(gz + c1.2) + 0.5)
                            posSum += (p0 + (p1 - p0) * t) * vSize
                            crossings += 1
                        }
                    }
                    guard crossings > 0 else { continue }
                    let avgPos = posSum / Float(crossings)
                    let avgRGB = rgbCount > 0 ? (rgbSum / rgbCount) : SIMD3<Float>(150, 154, 150)
                    let col = SIMD3<UInt8>(
                        UInt8(clamping: Int(avgRGB.x.rounded())),
                        UInt8(clamping: Int(avgRGB.y.rounded())),
                        UInt8(clamping: Int(avgRGB.z.rounded()))
                    )
                    verts[GlobalCellKey(gx, gy, gz)] = CellVertex(
                        position: avgPos,
                        confidence: wSum / Float(valid),
                        color: col
                    )
                }
            }
        }

        // 2. Emit outward-oriented quads for each sign-changing voxel edge owned by this chunk
        //    (referencing neighboring -x/-y/-z cells by GlobalCellKey so chunk boundaries are strictly sealed).
        for lz: Int32 in 0..<8 {
            for ly: Int32 in 0..<8 {
                for lx: Int32 in 0..<8 {
                    let gx = ox + lx, gy = oy + ly, gz = oz + lz
                    guard let v0 = store.voxel(gx: gx, gy: gy, gz: gz), v0.weight >= minWeight else { continue }

                    // +X edge -> quad in YZ plane
                    if let vx = store.voxel(gx: gx + 1, gy: gy, gz: gz), vx.weight >= minWeight,
                       (v0.tsdf < 0) != (vx.tsdf < 0) {
                        let c0 = GlobalCellKey(gx, gy - 1, gz - 1)
                        let c1 = GlobalCellKey(gx, gy,     gz - 1)
                        let c2 = GlobalCellKey(gx, gy,     gz)
                        let c3 = GlobalCellKey(gx, gy - 1, gz)
                        if v0.tsdf < 0 {
                            tris.append((c0, c1, c2)); tris.append((c0, c2, c3))
                        } else {
                            tris.append((c0, c2, c1)); tris.append((c0, c3, c2))
                        }
                    }

                    // +Y edge -> quad in XZ plane
                    if let vy = store.voxel(gx: gx, gy: gy + 1, gz: gz), vy.weight >= minWeight,
                       (v0.tsdf < 0) != (vy.tsdf < 0) {
                        let c0 = GlobalCellKey(gx - 1, gy, gz - 1)
                        let c1 = GlobalCellKey(gx - 1, gy, gz)
                        let c2 = GlobalCellKey(gx,     gy, gz)
                        let c3 = GlobalCellKey(gx,     gy, gz - 1)
                        if v0.tsdf < 0 {
                            tris.append((c0, c1, c2)); tris.append((c0, c2, c3))
                        } else {
                            tris.append((c0, c2, c1)); tris.append((c0, c3, c2))
                        }
                    }

                    // +Z edge -> quad in XY plane
                    if let vz = store.voxel(gx: gx, gy: gy, gz: gz + 1), vz.weight >= minWeight,
                       (v0.tsdf < 0) != (vz.tsdf < 0) {
                        let c0 = GlobalCellKey(gx - 1, gy - 1, gz)
                        let c1 = GlobalCellKey(gx,     gy - 1, gz)
                        let c2 = GlobalCellKey(gx,     gy,     gz)
                        let c3 = GlobalCellKey(gx - 1, gy,     gz)
                        if v0.tsdf < 0 {
                            tris.append((c0, c1, c2)); tris.append((c0, c2, c3))
                        } else {
                            tris.append((c0, c2, c1)); tris.append((c0, c3, c2))
                        }
                    }
                }
            }
        }

        return ChunkSurfaceCache(vertices: verts, triangles: tris)
    }

    private func compactAllChunks() -> UnifiedLiveMeshSnapshot {
        var keyToIndex: [GlobalCellKey: UInt32] = [:]
        var positions: [SIMD3<Float>] = []
        var confidences: [Float] = []
        var colors: [SIMD3<UInt8>] = []

        var totalVerts = 0
        var totalTris = 0
        for cache in chunkCaches.values {
            totalVerts += cache.vertices.count
            totalTris += cache.triangles.count
        }
        keyToIndex.reserveCapacity(totalVerts)
        positions.reserveCapacity(totalVerts)
        confidences.reserveCapacity(totalVerts)
        colors.reserveCapacity(totalVerts)

        for cache in chunkCaches.values {
            for (k, v) in cache.vertices {
                let idx = UInt32(positions.count)
                keyToIndex[k] = idx
                positions.append(v.position)
                confidences.append(v.confidence)
                colors.append(v.color)
            }
        }

        var indices: [UInt32] = []
        indices.reserveCapacity(totalTris * 3)
        for cache in chunkCaches.values {
            for (a, b, c) in cache.triangles {
                guard let ia = keyToIndex[a], let ib = keyToIndex[b], let ic = keyToIndex[c] else { continue }
                indices.append(ia)
                indices.append(ib)
                indices.append(ic)
            }
        }

        return UnifiedLiveMeshSnapshot(
            positions: positions,
            confidences: confidences,
            colors: colors,
            indices: indices,
            activeChunkCount: chunkCaches.count
        )
    }
}

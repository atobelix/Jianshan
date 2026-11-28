import Foundation
import simd
import JianshanDomain

/// Metric depth frame with camera pose and intrinsics for true projective TSDF fusion.
public struct DepthMapFrame: Sendable {
    public let width: Int
    public let height: Int
    /// Metric depth in meters (row-major `y * width + x`; <= 0 means invalid).
    public let depths: [Float]
    /// RGBA8 image bytes at depth map resolution (`width * height * 4`).
    public let rgbBytes: [UInt8]
    public let camToWorld: simd_float4x4
    public let worldToCam: simd_float4x4
    public let fx: Float
    public let fy: Float
    public let cx: Float
    public let cy: Float

    public init(
        width: Int,
        height: Int,
        depths: [Float],
        rgbBytes: [UInt8],
        camToWorld: simd_float4x4,
        fx: Float,
        fy: Float,
        cx: Float,
        cy: Float
    ) {
        self.width = width
        self.height = height
        self.depths = depths
        self.rgbBytes = rgbBytes
        self.camToWorld = camToWorld
        self.worldToCam = camToWorld.inverse
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
    }
}

/// True 3D Sparse Hash Truncated Signed Distance Field (TSDF) volume with:
/// - True projective multi-view TSDF fusion (prevents multi-layer onion-skin surfaces)
/// - Continuous projective free-space carving + ray-march carving
/// - Exact 3D Surface Nets manifold triangle mesh extraction with fused RGB vertex colors
public final class SpatialTSDFVolume: @unchecked Sendable {
    public struct VoxelKey: Hashable, Sendable {
        public let x: Int32
        public let y: Int32
        public let z: Int32

        public init(_ x: Int32, _ y: Int32, _ z: Int32) {
            self.x = x; self.y = y; self.z = z
        }
    }

    private struct VoxelData {
        var tsdf: Float      // Signed distance in [-1, +1] (positive = free space, negative = behind surface)
        var weight: Float    // Accumulated multi-view confidence weight
        var colorSum: SIMD3<Float>
        var colorWeight: Float
    }

    public let voxelSize: Float
    public let truncationDistance: Float
    public let maxVoxelCount: Int
    private let lock = NSLock()
    private var voxels: [VoxelKey: VoxelData] = [:]

    public init(voxelSize: Float = 0.035, maxVoxelCount: Int = 2_000_000) {
        self.voxelSize = max(0.015, voxelSize)
        self.truncationDistance = self.voxelSize * 5.0
        self.maxVoxelCount = max(1_000, maxVoxelCount)
    }

    /// Returns high-confidence already-fused surface voxel centers so subsequent frames can align
    /// their monocular depth scale/shift directly onto the evolving TSDF surface (preventing layer drift).
    public func sampleSurfaceAnchors(minWeight: Float = 1.5, maxCount: Int = 600) -> [[Double]] {
        lock.lock()
        defer { lock.unlock() }
        var anchors: [[Double]] = []
        let candidates = voxels.filter { $0.value.weight >= minWeight && abs($0.value.tsdf) <= 0.28 }
        guard !candidates.isEmpty else { return [] }
        let step = max(1, candidates.count / max(1, maxCount))
        var idx = 0
        for (k, _) in candidates {
            defer { idx += 1 }
            guard idx % step == 0 else { continue }
            anchors.append([
                (Double(k.x) + 0.5) * Double(voxelSize),
                (Double(k.y) + 0.5) * Double(voxelSize),
                (Double(k.z) + 0.5) * Double(voxelSize)
            ])
            if anchors.count >= maxCount { break }
        }
        return anchors
    }

    /// True projective TSDF integration:
    /// 1. Projects all existing allocated voxels into the camera depth map for continuous
    ///    multi-view averaging & exact free-space carving (eliminates parallel onion-skin layers).
    /// 2. Allocates new surface-band voxels for freshly observed regions within `maxVoxelCount`.
    public func integrateDepthMap(
        _ frame: DepthMapFrame,
        sampleStride: Int = 4,
        frameWeight: Float = 1.0
    ) {
        lock.lock()
        defer { lock.unlock() }

        let w = frame.width
        let h = frame.height
        guard w > 4, h > 4, frame.depths.count == w * h else { return }

        let trunc = truncationDistance
        let invVoxel = 1.0 / voxelSize
        let hasRGB = frame.rgbBytes.count >= w * h * 4

        // Pass 1: Projective update of ALL existing voxels visible in this camera frustum
        let existingKeys = Array(voxels.keys)
        for key in existingKeys {
            let worldPos = SIMD3<Float>(
                (Float(key.x) + 0.5) * voxelSize,
                (Float(key.y) + 0.5) * voxelSize,
                (Float(key.z) + 0.5) * voxelSize
            )
            let camH = frame.worldToCam * SIMD4<Float>(worldPos.x, worldPos.y, worldPos.z, 1.0)
            let voxelZ = -camH.z
            guard voxelZ > 0.2 && voxelZ < 7.5 else { continue }

            let u = Int((camH.x * frame.fx / voxelZ + frame.cx).rounded())
            let v = Int((-camH.y * frame.fy / voxelZ + frame.cy).rounded())
            guard u >= 1, u < w - 1, v >= 1, v < h - 1 else { continue }

            let measuredZ = frame.depths[v * w + u]
            guard measuredZ.isFinite && measuredZ > 0.25 && measuredZ < 7.5 else { continue }

            let sdf = measuredZ - voxelZ
            guard sdf >= -trunc else { continue } // Behind surface beyond truncation band -> ignore

            let normalizedTSDF = simd_clamp(sdf / trunc, -1.0, 1.0)
            // Aggressive free-space carving when a voxel sits decisively in front of a later observed surface
            // so earlier drifted closer layers are cleanly erased instead of forming double-walled shelves.
            let obsW: Float = sdf > trunc ? (frameWeight * 2.4) : frameWeight

            guard var existing = voxels[key] else { continue }
            let newWeight = min(existing.weight + obsW, 60.0)
            existing.tsdf = (existing.tsdf * existing.weight + normalizedTSDF * obsW) / newWeight
            existing.weight = newWeight

            if hasRGB && abs(sdf) <= voxelSize * 1.5 {
                let rgbIdx = (v * w + u) * 4
                let rgb = SIMD3<Float>(
                    Float(frame.rgbBytes[rgbIdx]),
                    Float(frame.rgbBytes[rgbIdx + 1]),
                    Float(frame.rgbBytes[rgbIdx + 2])
                )
                existing.colorSum += rgb * frameWeight
                existing.colorWeight += frameWeight
            }
            voxels[key] = existing
        }

        // Pass 2: Allocate new voxels in the surface band around observed depth pixels
        let camPos = SIMD3<Float>(frame.camToWorld.columns.3.x, frame.camToWorld.columns.3.y, frame.camToWorld.columns.3.z)
        let step = max(2, sampleStride)
        let bandOffsets: [Float] = [-2.0, -1.0, 0.0, 1.0, 2.0]

        for py in stride(from: step, to: h - step, by: step) {
            for px in stride(from: step, to: w - step, by: step) {
                let z = frame.depths[py * w + px]
                guard z.isFinite && z > 0.25 && z < 7.0 else { continue }

                let xCam = (Float(px) - frame.cx) * z / frame.fx
                let yCam = -(Float(py) - frame.cy) * z / frame.fy
                let surfH = frame.camToWorld * SIMD4<Float>(xCam, yCam, -z, 1.0)
                let surf = SIMD3<Float>(surfH.x, surfH.y, surfH.z)
                let ray = surf - camPos
                let rayLen = simd_length(ray)
                guard rayLen > 0.2 else { continue }
                let dir = ray / rayLen

                let rgb: SIMD3<Float>
                if hasRGB {
                    let idx = (py * w + px) * 4
                    rgb = SIMD3<Float>(
                        Float(frame.rgbBytes[idx]),
                        Float(frame.rgbBytes[idx + 1]),
                        Float(frame.rgbBytes[idx + 2])
                    )
                } else {
                    rgb = SIMD3<Float>(150, 154, 150)
                }

                for mult in bandOffsets {
                    let offset = mult * voxelSize * 0.9
                    let pos = surf + dir * offset
                    let key = VoxelKey(
                        Int32(floor(pos.x * invVoxel)),
                        Int32(floor(pos.y * invVoxel)),
                        Int32(floor(pos.z * invVoxel))
                    )
                    guard voxels[key] == nil, voxels.count < maxVoxelCount else { continue }
                    let normalizedTSDF = simd_clamp((-offset) / trunc, -1.0, 1.0)
                    let colorW: Float = abs(mult) <= 1.0 ? frameWeight : 0.0
                    voxels[key] = VoxelData(
                        tsdf: normalizedTSDF,
                        weight: frameWeight,
                        colorSum: colorW > 0 ? rgb * colorW : .zero,
                        colorWeight: colorW
                    )
                }
            }
        }
    }

    public var allocatedVoxelCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return voxels.count
    }

    /// Integrates a batch of metric 3D RGB surface points observed from `cameraPosition`.
    /// Updates TSDF near each surface point AND carves free-space voxels along the viewing ray
    /// to eliminate early transient ghost points. Respects `maxVoxelCount` memory budget.
    public func integrate(
        points: [[Double]],
        colors: [[UInt8]],
        cameraPosition: SIMD3<Float>,
        frameWeight: Float = 1.0
    ) {
        lock.lock()
        defer { lock.unlock() }

        let hasColor = colors.count == points.count
        let invVoxel = 1.0 / voxelSize
        let trunc = truncationDistance

        for i in points.indices where points[i].count == 3 {
            let surf = SIMD3<Float>(Float(points[i][0]), Float(points[i][1]), Float(points[i][2]))
            let ray = surf - cameraPosition
            let rayLen = simd_length(ray)
            guard rayLen > 0.15 && rayLen < 9.0 else { continue }
            let dir = ray / rayLen

            let rgb: SIMD3<Float>
            if hasColor {
                rgb = SIMD3<Float>(Float(colors[i][0]), Float(colors[i][1]), Float(colors[i][2]))
            } else {
                rgb = SIMD3<Float>(150, 154, 150)
            }

            // 1. Update TSDF band around the observed surface [-trunc, +trunc]
            let steps = [-2, -1, 0, 1, 2]
            for s in steps {
                let offset = Float(s) * voxelSize * 0.85
                let samplePos = surf + dir * offset
                // Signed distance: positive in front of surface (offset < 0), negative behind (offset > 0)
                let sdf = -offset
                let normalizedTSDF = simd_clamp(sdf / trunc, -1.0, 1.0)
                let key = VoxelKey(
                    Int32(floor(samplePos.x * invVoxel)),
                    Int32(floor(samplePos.y * invVoxel)),
                    Int32(floor(samplePos.z * invVoxel))
                )

                // Weight color strongest right on the surface
                let colorW = s == 0 ? frameWeight : (abs(s) == 1 ? frameWeight * 0.45 : 0.0)
                if var existing = voxels[key] {
                    // Multi-view consistency: agreeing observations reinforce weight; conflicting ones blend smoothly
                    let newWeight = min(existing.weight + frameWeight, 50.0)
                    existing.tsdf = (existing.tsdf * existing.weight + normalizedTSDF * frameWeight) / newWeight
                    existing.weight = newWeight
                    if colorW > 0 {
                        existing.colorSum += rgb * colorW
                        existing.colorWeight += colorW
                    }
                    voxels[key] = existing
                } else if voxels.count < maxVoxelCount {
                    voxels[key] = VoxelData(
                        tsdf: normalizedTSDF,
                        weight: frameWeight,
                        colorSum: colorW > 0 ? rgb * colorW : .zero,
                        colorWeight: colorW
                    )
                }
            }

            // 2. Ray-marched free-space carving: step along the viewing ray in front of the
            // surface band and erode any already-allocated ghost voxels (zero new allocations).
            let carveEnd = rayLen - trunc * 1.15
            if carveEnd > 0.25 {
                let carveStart = max(0.25, rayLen * 0.15)
                let carveStep = max(voxelSize * 0.9, (carveEnd - carveStart) / 36.0)
                var dist = carveStart
                while dist < carveEnd {
                    let freePos = cameraPosition + dir * dist
                    let freeKey = VoxelKey(
                        Int32(floor(freePos.x * invVoxel)),
                        Int32(floor(freePos.y * invVoxel)),
                        Int32(floor(freePos.z * invVoxel))
                    )
                    if var ghost = voxels[freeKey], ghost.tsdf < 0.75 {
                        // Push transient ghost voxel decisively into positive free space
                        let carveW = frameWeight * 0.75
                        let totalW = min(ghost.weight + carveW, 50.0)
                        ghost.tsdf = (ghost.tsdf * ghost.weight + 1.0 * carveW) / totalW
                        ghost.weight = totalW
                        voxels[freeKey] = ghost
                    }
                    dist += carveStep
                }
            }
        }
    }

    /// Extracts a true 3D manifold triangle mesh using 3D Surface Nets over all voxels
    /// meeting `minConfidenceWeight`, preserving full 3D overhangs, chairs, walls, and ground.
    /// Evaluates cells in-place around negative surface voxels without pre-building an 8x candidate set.
    public func extractSurfaceNetsMesh(minConfidenceWeight: Float = 1.0) -> TerrainMesh {
        lock.lock()
        defer { lock.unlock() }

        var cellToVertexIndex: [VoxelKey: Int] = [:]
        var visitedCells: Set<VoxelKey> = []
        var vertices: [[Double]] = []
        var colors: [[UInt8]] = []

        let cornerOffsets: [(Int32, Int32, Int32)] = [
            (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
            (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)
        ]
        let cubeEdges: [(Int, Int)] = [
            (0, 1), (2, 3), (4, 5), (6, 7),
            (0, 2), (1, 3), (4, 6), (5, 7),
            (0, 4), (1, 5), (2, 6), (3, 7)
        ]

        // Only cells adjacent to a negative-side surface voxel can contain a zero-crossing.
        for (k, v) in voxels where v.weight >= minConfidenceWeight && v.tsdf < 0 && v.tsdf > -0.85 {
            for ox: Int32 in -1...0 {
                for oy: Int32 in -1...0 {
                    for oz: Int32 in -1...0 {
                        let cell = VoxelKey(k.x + ox, k.y + oy, k.z + oz)
                        guard visitedCells.insert(cell).inserted else { continue }

                        var vals = [Float](repeating: 1.0, count: 8)
                        var validCorners = 0
                        var colSum = SIMD3<Float>(0, 0, 0)
                        var colW: Float = 0.0

                        for (ci, off) in cornerOffsets.enumerated() {
                            let ck = VoxelKey(cell.x + off.0, cell.y + off.1, cell.z + off.2)
                            if let d = voxels[ck], d.weight >= minConfidenceWeight {
                                vals[ci] = d.tsdf
                                validCorners += 1
                                if d.colorWeight > 0 {
                                    colSum += (d.colorSum / d.colorWeight) * d.weight
                                    colW += d.weight
                                }
                            }
                        }
                        guard validCorners >= 4 else { continue }

                        var crossingSum = SIMD3<Float>(0, 0, 0)
                        var crossingCount = 0
                        for (a, b) in cubeEdges {
                            let va = vals[a], vb = vals[b]
                            if (va < 0 && vb >= 0) || (vb < 0 && va >= 0) {
                                let t = va / (va - vb)
                                let oa = cornerOffsets[a]
                                let ob = cornerOffsets[b]
                                let px = Float(cell.x + oa.0) + t * Float(ob.0 - oa.0)
                                let py = Float(cell.y + oa.1) + t * Float(ob.1 - oa.1)
                                let pz = Float(cell.z + oa.2) + t * Float(ob.2 - oa.2)
                                crossingSum += SIMD3<Float>(px, py, pz)
                                crossingCount += 1
                            }
                        }

                        guard crossingCount > 0 else { continue }
                        let center = (crossingSum / Float(crossingCount)) * voxelSize
                        cellToVertexIndex[cell] = vertices.count
                        vertices.append([Double(center.x), Double(center.y), Double(center.z)])

                        if colW > 0 {
                            let avg = colSum / colW
                            colors.append([
                                UInt8(clamping: Int(avg.x.rounded())),
                                UInt8(clamping: Int(avg.y.rounded())),
                                UInt8(clamping: Int(avg.z.rounded()))
                            ])
                        } else {
                            colors.append([150, 154, 150])
                        }
                    }
                }
            }
        }

        // 2. Emit 2 triangles (1 quad) for every sign-changing grid edge shared by 4 surface cells
        var triangles: [(Int, Int, Int)] = []
        triangles.reserveCapacity(vertices.count * 2)

        func emitQuad(_ v0: Int, _ v1: Int, _ v2: Int, _ v3: Int, inwardPositive: Bool) {
            if inwardPositive {
                triangles.append((v0, v1, v2))
                triangles.append((v0, v2, v3))
            } else {
                triangles.append((v0, v2, v1))
                triangles.append((v0, v3, v2))
            }
        }

        for (cell, v0) in cellToVertexIndex {
            let d0 = voxels[cell]?.tsdf ?? 1.0
            let isNeg = d0 < 0

            let dx = voxels[VoxelKey(cell.x + 1, cell.y, cell.z)]?.tsdf ?? 1.0
            if isNeg != (dx < 0),
               let v1 = cellToVertexIndex[VoxelKey(cell.x, cell.y - 1, cell.z)],
               let v2 = cellToVertexIndex[VoxelKey(cell.x, cell.y - 1, cell.z - 1)],
               let v3 = cellToVertexIndex[VoxelKey(cell.x, cell.y, cell.z - 1)] {
                emitQuad(v0, v1, v2, v3, inwardPositive: isNeg)
            }

            let dy = voxels[VoxelKey(cell.x, cell.y + 1, cell.z)]?.tsdf ?? 1.0
            if isNeg != (dy < 0),
               let v1 = cellToVertexIndex[VoxelKey(cell.x, cell.y, cell.z - 1)],
               let v2 = cellToVertexIndex[VoxelKey(cell.x - 1, cell.y, cell.z - 1)],
               let v3 = cellToVertexIndex[VoxelKey(cell.x - 1, cell.y, cell.z)] {
                emitQuad(v0, v1, v2, v3, inwardPositive: isNeg)
            }

            let dz = voxels[VoxelKey(cell.x, cell.y, cell.z + 1)]?.tsdf ?? 1.0
            if isNeg != (dz < 0),
               let v1 = cellToVertexIndex[VoxelKey(cell.x - 1, cell.y, cell.z)],
               let v2 = cellToVertexIndex[VoxelKey(cell.x - 1, cell.y - 1, cell.z)],
               let v3 = cellToVertexIndex[VoxelKey(cell.x, cell.y - 1, cell.z)] {
                emitQuad(v0, v1, v2, v3, inwardPositive: isNeg)
            }
        }

        return TerrainMesh(vertices: vertices, triangles: triangles, vertexColors: colors)
    }

    /// Fast high-confidence colored point-cloud snapshot for live frame-by-frame reconstruction preview.
    public func extractColoredPreviewCloud(minConfidenceWeight: Float = 1.0, maxPoints: Int = 8000) -> TerrainMesh {
        lock.lock()
        defer { lock.unlock() }
        var verts: [[Double]] = []
        var cols: [[UInt8]] = []
        let candidates = voxels.filter { $0.value.weight >= minConfidenceWeight && abs($0.value.tsdf) <= 0.45 }
        let strideStep = max(1, candidates.count / max(1, maxPoints))
        var idx = 0
        for (k, d) in candidates {
            defer { idx += 1 }
            guard idx % strideStep == 0 else { continue }
            let px = (Double(k.x) + 0.5) * Double(voxelSize)
            let py = (Double(k.y) + 0.5) * Double(voxelSize)
            let pz = (Double(k.z) + 0.5) * Double(voxelSize)
            verts.append([px, py, pz])
            if d.colorWeight > 0 {
                let avg = d.colorSum / d.colorWeight
                cols.append([
                    UInt8(clamping: Int(avg.x.rounded())),
                    UInt8(clamping: Int(avg.y.rounded())),
                    UInt8(clamping: Int(avg.z.rounded()))
                ])
            } else {
                cols.append([150, 154, 150])
            }
        }
        return TerrainMesh(vertices: verts, triangles: [], vertexColors: cols)
    }
}

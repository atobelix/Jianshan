import Foundation
import simd
import SpatialFusionCore

/// Single continuous 2:1 balanced adaptive subdividing triangle mesh (Restricted Quadtree in 3D).
/// Starts as ONE coarse connected triangle net over the scanned scene and adaptively splits quads
/// into finer triangles (40cm -> 20cm -> 10cm -> 5cm -> 2.5cm) wherever Pure-Metal MVS dense depth
/// reveals real 3D geometry, edges, or curvature — with ZERO T-junctions, ZERO disconnected shards,
/// and ZERO floating air points.
public final class AdaptiveSurfaceMesh: @unchecked Sendable {

    public struct MeshRenderData: Sendable {
        /// Filled triangles (3 vertices per triangle) for subtle coverage tint.
        public let fillVertices: [SIMD3<Float>]
        /// Wireframe edges (2 vertices per segment) for crisp triangle net display.
        public let edgeVertices: [SIMD3<Float>]
        public let activeLeafCount: Int
        public let maxRefinedLevel: Int
    }

    private struct GridKey: Hashable {
        let ix: Int
        let iy: Int
    }

    private struct SurfaceVertex {
        var position: SIMD3<Float>
        var weight: Float
        var observations: Int
    }

    private struct QuadNode {
        let gx: Int
        let gy: Int
        let level: Int
        var isLeaf: Bool = true
        var children: [Int] = [] // 4 child indices when split: BL, BR, TR, TL
    }

    private let rootGridCount = 8
    private let maxLevel = 4          // 40cm -> 20cm -> 10cm -> 5cm -> 2.5cm
    private let finestSpan: Int       // 8 * 16 = 128
    private let halfExtentMeters: Float = 1.6

    private var isInitialized = false
    private var anchorOrigin: SIMD3<Float> = .zero
    private var axisU: SIMD3<Float> = SIMD3(1, 0, 0)
    private var axisV: SIMD3<Float> = SIMD3(0, 1, 0)
    private var axisN: SIMD3<Float> = SIMD3(0, 0, 1)

    private var vertices: [GridKey: SurfaceVertex] = [:]
    private var nodes: [QuadNode] = []
    private var leafByCell: [UInt64: Int] = [:] // packed (level, gx, gy) -> nodeIndex

    public init() {
        self.finestSpan = rootGridCount * (1 << maxLevel)
    }

    public func reset() {
        isInitialized = false
        vertices.removeAll(keepingCapacity: true)
        nodes.removeAll(keepingCapacity: true)
        leafByCell.removeAll(keepingCapacity: true)
    }

    /// Integrates one multi-view consistent dense MVS depth map into the single continuous adaptive mesh
    /// and returns the updated watertight fill + wireframe geometry for Metal rendering.
    public func integrate(
        keyframe: PureMetalMVSEngine.Keyframe,
        depth: [Float],
        confidence: [Float]
    ) -> MeshRenderData? {
        let w = keyframe.width
        let h = keyframe.height
        guard depth.count == w * h, confidence.count == w * h else { return nil }

        if !isInitialized {
            guard initializeAnchor(keyframe: keyframe, depth: depth) else { return nil }
        }

        let w2c = keyframe.w2cCV
        let c2wCV = w2c.inverse

        // Helper: sample median valid MVS depth in a 3x3 window around (u, v)
        func sampleWorldPoint(for worldPos: SIMD3<Float>) -> (point: SIMD3<Float>, depth: Float, conf: Float)? {
            let lp = w2c * SIMD4<Float>(worldPos, 1)
            guard lp.z > 0.15, lp.z < 6.0 else { return nil }
            let u = Int((keyframe.fx * (lp.x / lp.z) + keyframe.cx).rounded())
            let v = Int((keyframe.fy * (lp.y / lp.z) + keyframe.cy).rounded())
            guard u >= 1, u < w - 1, v >= 1, v < h - 1 else { return nil }

            var bestZ: Float = 0
            var bestC: Float = 0
            var samples: [Float] = []
            samples.reserveCapacity(9)
            for dy in -1...1 {
                for dx in -1...1 {
                    let idx = (v + dy) * w + (u + dx)
                    let z = depth[idx]
                    let c = confidence[idx]
                    if z > 0.15 && z < 6.0 && c > 0.1 {
                        samples.append(z)
                        if c > bestC { bestC = c }
                    }
                }
            }
            guard samples.count >= 3 else { return nil }
            samples.sort()
            bestZ = samples[samples.count / 2]

            let rayX = (Float(u) - keyframe.cx) / keyframe.fx * bestZ
            let rayY = (Float(v) - keyframe.cy) / keyframe.fy * bestZ
            let wp4 = c2wCV * SIMD4<Float>(rayX, rayY, bestZ, 1)
            return (SIMD3<Float>(wp4.x, wp4.y, wp4.z), bestZ, bestC)
        }

        // 1. Pull existing mesh vertices smoothly onto the verified MVS 3D surface
        let allKeys = Array(vertices.keys)
        for key in allKeys {
            guard var v = vertices[key] else { continue }
            guard let hit = sampleWorldPoint(for: v.position) else { continue }
            let normalOffset = abs(simd_dot(hit.point - anchorOrigin, axisN))
            guard normalOffset < 1.8 else { continue }

            if v.observations == 0 {
                v.position = hit.point
                v.weight = hit.conf
                v.observations = 1
            } else {
                let delta = hit.point - v.position
                let dist = simd_length(delta)
                if dist < 0.35 {
                    let alpha = min(0.40, hit.conf / (v.weight + hit.conf))
                    let lerped = v.position + delta * alpha
                    let move = lerped - v.position
                    let moveLen = simd_length(move)
                    if moveLen > 0.05 {
                        v.position += (move / moveLen) * 0.05
                    } else {
                        v.position = lerped
                    }
                    v.weight = min(20.0, v.weight + hit.conf)
                    v.observations += 1
                }
            }
            vertices[key] = v
        }

        // 2. Adaptive Subdivision: split observed quads where 3D relief deviates from the coarse face
        var toSplit: [Int] = []
        for idx in nodes.indices {
            let node = nodes[idx]
            guard node.isLeaf, node.level < maxLevel else { continue }
            let span = 1 << (maxLevel - node.level)
            guard let v00 = vertices[GridKey(ix: node.gx, iy: node.gy)],
                  let v10 = vertices[GridKey(ix: node.gx + span, iy: node.gy)],
                  let v11 = vertices[GridKey(ix: node.gx + span, iy: node.gy + span)],
                  let v01 = vertices[GridKey(ix: node.gx, iy: node.gy + span)] else { continue }
            let obsCorners = (v00.observations > 0 ? 1 : 0) + (v10.observations > 0 ? 1 : 0)
                + (v11.observations > 0 ? 1 : 0) + (v01.observations > 0 ? 1 : 0)
            guard obsCorners >= 2 else { continue }

            let centerPos = (v00.position + v10.position + v11.position + v01.position) * 0.25
            guard let hit = sampleWorldPoint(for: centerPos) else { continue }
            let residual = simd_distance(centerPos, hit.point)
            let splitThreshold: Float = node.level == 0 ? 0.012 : (node.level == 1 ? 0.016 : (node.level == 2 ? 0.018 : 0.022))
            if residual > splitThreshold || (node.level < 2 && hit.depth < 1.8) {
                toSplit.append(idx)
            }
        }

        // Cap splits per frame for silky 60fps UI responsiveness
        for idx in toSplit.prefix(48) {
            splitNode(idx, sampleWorldPoint: sampleWorldPoint)
        }

        // 3. Enforce 2:1 Quadtree Balance across cardinal neighbors (guarantees zero cracks/T-junctions)
        enforceBalance(sampleWorldPoint: sampleWorldPoint)

        // 4. Emit SINGLE largest connected observed manifold (fill + wireframe)
        return buildConnectedRenderData()
    }

    // MARK: - Anchor & Quadtree Maintenance

    private func initializeAnchor(keyframe: PureMetalMVSEngine.Keyframe, depth: [Float]) -> Bool {
        let w = keyframe.width
        let h = keyframe.height
        let c2wCV = keyframe.w2cCV.inverse
        var pts: [SIMD3<Float>] = []
        var zs: [Float] = []
        pts.reserveCapacity(512)
        zs.reserveCapacity(512)

        for y in stride(from: 4, to: h - 4, by: 4) {
            for x in stride(from: 4, to: w - 4, by: 4) {
                let z = depth[y * w + x]
                guard z > 0.2, z < 4.5 else { continue }
                let rx = (Float(x) - keyframe.cx) / keyframe.fx * z
                let ry = (Float(y) - keyframe.cy) / keyframe.fy * z
                let wp4 = c2wCV * SIMD4<Float>(rx, ry, z, 1)
                pts.append(SIMD3<Float>(wp4.x, wp4.y, wp4.z))
                zs.append(z)
            }
        }
        guard pts.count >= 40 else { return false }

        // Median center along each axis for outlier-immune anchor
        let xs = pts.map(\.x).sorted()
        let ys = pts.map(\.y).sorted()
        let zsW = pts.map(\.z).sorted()
        let mid = pts.count / 2
        anchorOrigin = SIMD3<Float>(xs[mid], ys[mid], zsW[mid])

        // Align tangent frame to the initial camera view plane (faces user cleanly for both horizontal & vertical 3D objects)
        let camN = -keyframe.forwardDir
        let camRight = simd_normalize(SIMD3<Float>(keyframe.cameraToWorld.columns.0.x, keyframe.cameraToWorld.columns.0.y, keyframe.cameraToWorld.columns.0.z))
        let camUp = simd_normalize(simd_cross(camN, camRight))
        axisN = simd_normalize(camN)
        axisU = camRight
        axisV = camUp

        // Create initial 8x8 coarse continuous mesh
        let rootSpan = 1 << maxLevel
        nodes.removeAll(keepingCapacity: true)
        leafByCell.removeAll(keepingCapacity: true)
        vertices.removeAll(keepingCapacity: true)

        for ry in 0...rootGridCount {
            for rx in 0...rootGridCount {
                let key = GridKey(ix: rx * rootSpan, iy: ry * rootSpan)
                vertices[key] = SurfaceVertex(position: defaultPlanePosition(for: key), weight: 0, observations: 0)
            }
        }
        for ry in 0..<rootGridCount {
            for rx in 0..<rootGridCount {
                let gx = rx * rootSpan
                let gy = ry * rootSpan
                let idx = nodes.count
                nodes.append(QuadNode(gx: gx, gy: gy, level: 0))
                leafByCell[packCell(level: 0, gx: gx, gy: gy)] = idx
            }
        }
        isInitialized = true
        return true
    }

    private func defaultPlanePosition(for key: GridKey) -> SIMD3<Float> {
        let u = (Float(key.ix) / Float(finestSpan) * 2.0 - 1.0) * halfExtentMeters
        let v = (Float(key.iy) / Float(finestSpan) * 2.0 - 1.0) * halfExtentMeters
        return anchorOrigin + axisU * u + axisV * v
    }

    private func splitNode(
        _ idx: Int,
        sampleWorldPoint: (SIMD3<Float>) -> (point: SIMD3<Float>, depth: Float, conf: Float)?
    ) {
        guard idx < nodes.count, nodes[idx].isLeaf, nodes[idx].level < maxLevel else { return }
        let node = nodes[idx]
        let span = 1 << (maxLevel - node.level)
        let half = span >> 1
        let childLevel = node.level + 1

        let k00 = GridKey(ix: node.gx, iy: node.gy)
        let k20 = GridKey(ix: node.gx + span, iy: node.gy)
        let k22 = GridKey(ix: node.gx + span, iy: node.gy + span)
        let k02 = GridKey(ix: node.gx, iy: node.gy + span)

        let p00 = vertices[k00]?.position ?? defaultPlanePosition(for: k00)
        let p20 = vertices[k20]?.position ?? defaultPlanePosition(for: k20)
        let p22 = vertices[k22]?.position ?? defaultPlanePosition(for: k22)
        let p02 = vertices[k02]?.position ?? defaultPlanePosition(for: k02)

        func ensureVertex(_ key: GridKey, fallback: SIMD3<Float>) {
            if vertices[key] != nil { return }
            if let hit = sampleWorldPoint(fallback), abs(simd_dot(hit.point - anchorOrigin, axisN)) < 1.8 {
                vertices[key] = SurfaceVertex(position: hit.point, weight: hit.conf, observations: 1)
            } else {
                let parentObs = ((vertices[k00]?.observations ?? 0) + (vertices[k20]?.observations ?? 0)
                                 + (vertices[k22]?.observations ?? 0) + (vertices[k02]?.observations ?? 0)) > 0 ? 1 : 0
                vertices[key] = SurfaceVertex(position: fallback, weight: 0.25, observations: parentObs)
            }
        }

        ensureVertex(GridKey(ix: node.gx + half, iy: node.gy), fallback: (p00 + p20) * 0.5)
        ensureVertex(GridKey(ix: node.gx + span, iy: node.gy + half), fallback: (p20 + p22) * 0.5)
        ensureVertex(GridKey(ix: node.gx + half, iy: node.gy + span), fallback: (p02 + p22) * 0.5)
        ensureVertex(GridKey(ix: node.gx, iy: node.gy + half), fallback: (p00 + p02) * 0.5)
        ensureVertex(GridKey(ix: node.gx + half, iy: node.gy + half), fallback: (p00 + p20 + p22 + p02) * 0.25)

        leafByCell.removeValue(forKey: packCell(level: node.level, gx: node.gx, gy: node.gy))
        let offsets = [(0, 0), (half, 0), (half, half), (0, half)]
        var childIndices: [Int] = []
        childIndices.reserveCapacity(4)
        for (ox, oy) in offsets {
            let cgx = node.gx + ox
            let cgy = node.gy + oy
            let cIdx = nodes.count
            nodes.append(QuadNode(gx: cgx, gy: cgy, level: childLevel))
            leafByCell[packCell(level: childLevel, gx: cgx, gy: cgy)] = cIdx
            childIndices.append(cIdx)
        }
        nodes[idx].isLeaf = false
        nodes[idx].children = childIndices
    }

    private func enforceBalance(
        sampleWorldPoint: (SIMD3<Float>) -> (point: SIMD3<Float>, depth: Float, conf: Float)?
    ) {
        var changed = true
        var passes = 0
        while changed && passes < 4 {
            changed = false
            passes += 1
            var splits: [Int] = []
            for idx in nodes.indices {
                let n = nodes[idx]
                guard n.isLeaf, n.level >= 2 else { continue }
                let span = 1 << (maxLevel - n.level)
                // Check 4 cardinal neighbors at coarser levels (< n.level - 1)
                let dirs = [(-span, 0), (span, 0), (0, -span), (0, span)]
                for (dx, dy) in dirs {
                    let nx = n.gx + dx
                    let ny = n.gy + dy
                    guard nx >= 0, nx < finestSpan, ny >= 0, ny < finestSpan else { continue }
                    for coarseL in 0..<(n.level - 1) {
                        let cSpan = 1 << (maxLevel - coarseL)
                        let cgx = (nx / cSpan) * cSpan
                        let cgy = (ny / cSpan) * cSpan
                        if let coarseIdx = leafByCell[packCell(level: coarseL, gx: cgx, gy: cgy)] {
                            splits.append(coarseIdx)
                        }
                    }
                }
            }
            if !splits.isEmpty {
                for sIdx in Set(splits) {
                    splitNode(sIdx, sampleWorldPoint: sampleWorldPoint)
                    changed = true
                }
            }
        }
    }

    // MARK: - T-Junction-Free Single Connected Manifold Export

    private func buildConnectedRenderData() -> MeshRenderData {
        // Collect observed leaf nodes
        var observedLeaves: [Int] = []
        var leafIndexSet = Set<Int>()
        for (idx, n) in nodes.enumerated() where n.isLeaf {
            let span = 1 << (maxLevel - n.level)
            let obs = (vertices[GridKey(ix: n.gx, iy: n.gy)]?.observations ?? 0 > 0 ? 1 : 0)
                + (vertices[GridKey(ix: n.gx + span, iy: n.gy)]?.observations ?? 0 > 0 ? 1 : 0)
                + (vertices[GridKey(ix: n.gx + span, iy: n.gy + span)]?.observations ?? 0 > 0 ? 1 : 0)
                + (vertices[GridKey(ix: n.gx, iy: n.gy + span)]?.observations ?? 0 > 0 ? 1 : 0)
            if obs >= 3 {
                observedLeaves.append(idx)
                leafIndexSet.insert(idx)
            }
        }
        guard !observedLeaves.isEmpty else {
            return MeshRenderData(fillVertices: [], edgeVertices: [], activeLeafCount: 0, maxRefinedLevel: 0)
        }

        // Keep ONLY the single largest connected component of observed leaves (zero disconnected fragments!)
        var vertexToLeaves: [GridKey: [Int]] = [:]
        for idx in observedLeaves {
            let n = nodes[idx]
            let span = 1 << (maxLevel - n.level)
            for k in [
                GridKey(ix: n.gx, iy: n.gy),
                GridKey(ix: n.gx + span, iy: n.gy),
                GridKey(ix: n.gx + span, iy: n.gy + span),
                GridKey(ix: n.gx, iy: n.gy + span)
            ] {
                vertexToLeaves[k, default: []].append(idx)
            }
        }

        var visited = Set<Int>()
        var largestComponent: [Int] = []
        for start in observedLeaves where !visited.contains(start) {
            var comp: [Int] = []
            var queue: [Int] = [start]
            visited.insert(start)
            var head = 0
            while head < queue.count {
                let cur = queue[head]; head += 1
                comp.append(cur)
                let n = nodes[cur]
                let span = 1 << (maxLevel - n.level)
                for k in [
                    GridKey(ix: n.gx, iy: n.gy),
                    GridKey(ix: n.gx + span, iy: n.gy),
                    GridKey(ix: n.gx + span, iy: n.gy + span),
                    GridKey(ix: n.gx, iy: n.gy + span)
                ] {
                    for nb in vertexToLeaves[k] ?? [] where !visited.contains(nb) {
                        visited.insert(nb)
                        queue.append(nb)
                    }
                }
            }
            if comp.count > largestComponent.count {
                largestComponent = comp
            }
        }

        // Emit T-junction-free triangles + wireframe edges for the single connected mesh
        var fillVerts: [SIMD3<Float>] = []
        var edgeVerts: [SIMD3<Float>] = []
        fillVerts.reserveCapacity(largestComponent.count * 12)
        edgeVerts.reserveCapacity(largestComponent.count * 18)
        var maxL = 0

        func emitTri(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>) {
            // Skip stretched grazing spikes (> 0.65m edge)
            if simd_distance(a, b) > 0.65 || simd_distance(b, c) > 0.65 || simd_distance(c, a) > 0.65 {
                return
            }
            fillVerts.append(a); fillVerts.append(b); fillVerts.append(c)
            edgeVerts.append(a); edgeVerts.append(b)
            edgeVerts.append(b); edgeVerts.append(c)
            edgeVerts.append(c); edgeVerts.append(a)
        }

        for idx in largestComponent {
            let n = nodes[idx]
            if n.level > maxL { maxL = n.level }
            let span = 1 << (maxLevel - n.level)
            let half = span >> 1

            guard let pBL = vertices[GridKey(ix: n.gx, iy: n.gy)]?.position,
                  let pBR = vertices[GridKey(ix: n.gx + span, iy: n.gy)]?.position,
                  let pTR = vertices[GridKey(ix: n.gx + span, iy: n.gy + span)]?.position,
                  let pTL = vertices[GridKey(ix: n.gx, iy: n.gy + span)]?.position else { continue }

            // Check if any cardinal neighbor is 1 level finer (midpoint vertex exists)
            let mB = half > 0 ? vertices[GridKey(ix: n.gx + half, iy: n.gy)]?.position : nil
            let mR = half > 0 ? vertices[GridKey(ix: n.gx + span, iy: n.gy + half)]?.position : nil
            let mT = half > 0 ? vertices[GridKey(ix: n.gx + half, iy: n.gy + span)]?.position : nil
            let mL = half > 0 ? vertices[GridKey(ix: n.gx, iy: n.gy + half)]?.position : nil

            if mB == nil && mR == nil && mT == nil && mL == nil {
                emitTri(pBL, pBR, pTR)
                emitTri(pBL, pTR, pTL)
            } else {
                // Restricted quadtree fan from center prevents any T-junction cracks
                let center = (pBL + pBR + pTR + pTL) * 0.25
                var ring: [SIMD3<Float>] = [pBL]
                if let mB { ring.append(mB) }
                ring.append(pBR)
                if let mR { ring.append(mR) }
                ring.append(pTR)
                if let mT { ring.append(mT) }
                ring.append(pTL)
                if let mL { ring.append(mL) }
                for i in 0..<ring.count {
                    emitTri(center, ring[i], ring[(i + 1) % ring.count])
                }
            }
        }

        return MeshRenderData(
            fillVertices: fillVerts,
            edgeVertices: edgeVerts,
            activeLeafCount: largestComponent.count,
            maxRefinedLevel: maxL
        )
    }

    private func packCell(level: Int, gx: Int, gy: Int) -> UInt64 {
        (UInt64(level) << 32) | (UInt64(gx) << 16) | UInt64(gy)
    }
}

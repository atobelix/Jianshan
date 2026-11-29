import Foundation
import simd
import SpatialFusionCore

/// Single continuous 2:1 balanced adaptive subdividing triangle mesh (Restricted Quadtree in 3D).
///
/// Design invariants:
/// 1. ONE single watertight connected triangle sheet from the very first frame of recording
///    (zero hidden cells, zero deleted edges, zero fragmented islands).
/// 2. Parameterized as a smooth normal-displacement surface `P(u, v) = O + u*U + v*V + h(u, v)*N`,
///    making mesh self-intersection / folding mathematically impossible.
/// 3. Dual-source geometric fitting:
///    - Immediate ARKit 60fps VIO 3D feature points + plane anchors snap the sheet onto real objects
///      from frame 1 (no waiting, no mid-air floating).
///    - Multi-view consistent Pure-Metal MVS dense depth refines fine 3D relief & triggers in-place
///      1->4 quadtree subdivision (45cm -> 22.5cm -> 11.2cm -> 5.6cm -> 2.8cm).
/// 4. Per-vertex coverage `w in [0, 1]` drives translucent triangle color so the user immediately
///    sees uncovered coarse areas (warm amber) vs tightly fitted fine areas (theme teal).
public final class AdaptiveSurfaceMesh: @unchecked Sendable {

    public struct MeshRenderData: Sendable {
        /// Filled triangles: `SIMD4(x, y, z, coverage)` (3 vertices per triangle).
        public let fillVertices: [SIMD4<Float>]
        /// Wireframe edges: `SIMD4(x, y, z, coverage)` (2 vertices per segment).
        public let edgeVertices: [SIMD4<Float>]
        public let activeLeafCount: Int
        public let maxRefinedLevel: Int
        /// Fraction of surface leaves with confirmed 3D observations [0, 1].
        public let coverageRatio: Float
    }

    private struct GridKey: Hashable {
        let ix: Int
        let iy: Int
    }

    private struct SurfaceVertex {
        /// Displacement along `axisN` relative to `anchorOrigin`.
        var displacement: Float
        var weight: Float
        var observations: Int
        /// Cached world-space position `anchorOrigin + u*axisU + v*axisV + displacement*axisN`.
        var worldPos: SIMD3<Float>
    }

    private struct QuadNode {
        let gx: Int
        let gy: Int
        let level: Int
        var isLeaf: Bool = true
        var children: [Int] = []
    }

    private let rootGridCount = 8
    private let maxLevel = 4          // 45cm -> 22.5cm -> 11.2cm -> 5.6cm -> 2.8cm
    private let finestSpan: Int       // 8 * 16 = 128
    private let halfExtentMeters: Float = 1.8

    private var isInitialized = false
    private var anchorOrigin: SIMD3<Float> = .zero
    private var axisU: SIMD3<Float> = SIMD3(1, 0, 0)
    private var axisV: SIMD3<Float> = SIMD3(0, 1, 0)
    private var axisN: SIMD3<Float> = SIMD3(0, 0, 1)

    private var vertices: [GridKey: SurfaceVertex] = [:]
    private var nodes: [QuadNode] = []
    private var leafByCell: [UInt64: Int] = [:]

    public init() {
        self.finestSpan = rootGridCount * (1 << maxLevel)
    }

    public func reset() {
        isInitialized = false
        vertices.removeAll(keepingCapacity: true)
        nodes.removeAll(keepingCapacity: true)
        leafByCell.removeAll(keepingCapacity: true)
    }

    /// Immediately initializes (if needed) and drapes the single continuous mesh onto real-time
    /// ARKit VIO 3D feature points so the net appears and hugs real objects from the very first frame.
    public func integrateARKitPoints(
        points: [SIMD3<Float>],
        cameraTransform: simd_float4x4
    ) -> MeshRenderData? {
        if !isInitialized {
            initializeAnchor(cameraTransform: cameraTransform, seedPoints: points)
        }

        if !points.isEmpty {
            // Pull vertices smoothly toward nearby ARKit verified 3D points
            var accumDisp: [GridKey: Float] = [:]
            var accumW: [GridKey: Float] = [:]
            let cellSize0 = (halfExtentMeters * 2.0) / Float(rootGridCount)
            let influenceRadius = cellSize0 * 0.65

            for pt in points {
                let rel = pt - anchorOrigin
                let u = simd_dot(rel, axisU)
                let v = simd_dot(rel, axisV)
                let h = simd_dot(rel, axisN)
                guard abs(u) <= halfExtentMeters * 1.05,
                      abs(v) <= halfExtentMeters * 1.05,
                      abs(h) <= 2.4 else { continue }

                // Find local leaf cell containing (u, v)
                let fx = (u / halfExtentMeters * 0.5 + 0.5) * Float(finestSpan)
                let fy = (v / halfExtentMeters * 0.5 + 0.5) * Float(finestSpan)
                let ix = max(0, min(finestSpan - 1, Int(fx)))
                let iy = max(0, min(finestSpan - 1, Int(fy)))
                guard let leafIdx = findLeafContaining(ix: ix, iy: iy) else { continue }

                let n = nodes[leafIdx]
                let span = 1 << (maxLevel - n.level)
                let corners = [
                    GridKey(ix: n.gx, iy: n.gy),
                    GridKey(ix: n.gx + span, iy: n.gy),
                    GridKey(ix: n.gx + span, iy: n.gy + span),
                    GridKey(ix: n.gx, iy: n.gy + span)
                ]
                let leafSize = cellSize0 / Float(1 << n.level)
                let r = max(0.04, min(influenceRadius, leafSize * 1.1))
                let invR2 = 1.0 / (r * r)

                for key in corners {
                    guard let vert = vertices[key] else { continue }
                    let vRel = vert.worldPos - anchorOrigin
                    let du = u - simd_dot(vRel, axisU)
                    let dv = v - simd_dot(vRel, axisV)
                    let d2 = du * du + dv * dv
                    let w = exp(-d2 * invR2 * 2.0)
                    accumDisp[key, default: 0] += h * w
                    accumW[key, default: 0] += w
                }
            }

            for (key, sumW) in accumW where sumW > 0.05 {
                guard var vert = vertices[key], let sumH = accumDisp[key] else { continue }
                let targetH = sumH / sumW
                if vert.observations == 0 {
                    vert.displacement = targetH
                    vert.weight = min(1.5, sumW)
                    vert.observations = 1
                } else {
                    let alpha = min(0.35, sumW / (vert.weight + sumW + 0.5))
                    vert.displacement += (targetH - vert.displacement) * alpha
                    vert.weight = min(15.0, vert.weight + min(0.8, sumW))
                    vert.observations += 1
                }
                vert.worldPos = positionFor(key: key, displacement: vert.displacement)
                vertices[key] = vert
            }

            // Subdivide coarse leaves where ARKit points reveal clear 3D relief
            subdivideFromARKitPoints(points: points)
            enforceBalance(sampleDisplacement: nil)
            applyElasticRelaxation(iterations: 2)
        }

        return buildSingleContinuousRenderData()
    }

    /// Integrates one multi-view consistent dense MVS depth map into the single continuous adaptive mesh.
    public func integrateMVSDepth(
        keyframe: PureMetalMVSEngine.Keyframe,
        depth: [Float],
        confidence: [Float]
    ) -> MeshRenderData? {
        let w = keyframe.width
        let h = keyframe.height
        guard depth.count == w * h, confidence.count == w * h else { return nil }

        if !isInitialized {
            initializeAnchor(cameraTransform: keyframe.cameraToWorld, seedPoints: [])
        }

        let w2c = keyframe.w2cCV
        let c2wCV = w2c.inverse

        func sampleSurfaceHeight(for worldPos: SIMD3<Float>) -> (displacement: Float, depth: Float, conf: Float)? {
            let lp = w2c * SIMD4<Float>(worldPos, 1)
            guard lp.z > 0.18, lp.z < 5.5 else { return nil }
            let u = Int((keyframe.fx * (lp.x / lp.z) + keyframe.cx).rounded())
            let v = Int((keyframe.fy * (lp.y / lp.z) + keyframe.cy).rounded())
            guard u >= 1, u < w - 1, v >= 1, v < h - 1 else { return nil }

            var bestC: Float = 0
            var samples: [Float] = []
            samples.reserveCapacity(9)
            for dy in -1...1 {
                for dx in -1...1 {
                    let idx = (v + dy) * w + (u + dx)
                    let z = depth[idx]
                    let c = confidence[idx]
                    if z > 0.18 && z < 5.5 && c > 0.12 {
                        samples.append(z)
                        if c > bestC { bestC = c }
                    }
                }
            }
            guard samples.count >= 3 else { return nil }
            samples.sort()
            let medZ = samples[samples.count / 2]

            let rayX = (Float(u) - keyframe.cx) / keyframe.fx * medZ
            let rayY = (Float(v) - keyframe.cy) / keyframe.fy * medZ
            let wp4 = c2wCV * SIMD4<Float>(rayX, rayY, medZ, 1)
            let wp = SIMD3<Float>(wp4.x, wp4.y, wp4.z)
            let disp = simd_dot(wp - anchorOrigin, axisN)
            guard abs(disp) <= 2.4 else { return nil }
            return (disp, medZ, bestC)
        }

        // 1. Pull visible vertices smoothly along axisN onto the verified dense MVS 3D surface
        let allKeys = Array(vertices.keys)
        for key in allKeys {
            guard var vert = vertices[key] else { continue }
            guard let hit = sampleSurfaceHeight(for: vert.worldPos) else { continue }

            if vert.observations == 0 {
                vert.displacement = hit.displacement
                vert.weight = hit.conf * 1.5
                vert.observations = 2
            } else {
                // No 0.35m hard lockout: smoothly converge even from large initial offsets
                let diff = hit.displacement - vert.displacement
                let alpha = min(0.45, (hit.conf * 1.8) / (vert.weight + hit.conf * 1.8))
                let step = max(-0.18, min(0.18, diff * alpha))
                vert.displacement += step
                vert.weight = min(24.0, vert.weight + hit.conf)
                vert.observations += 1
            }
            vert.worldPos = positionFor(key: key, displacement: vert.displacement)
            vertices[key] = vert
        }

        // 2. Adaptive 1->4 Subdivision wherever 3D relief deviates from the coarse face
        var toSplit: [Int] = []
        for idx in nodes.indices {
            let node = nodes[idx]
            guard node.isLeaf, node.level < maxLevel else { continue }
            let span = 1 << (maxLevel - node.level)
            guard let v00 = vertices[GridKey(ix: node.gx, iy: node.gy)],
                  let v10 = vertices[GridKey(ix: node.gx + span, iy: node.gy)],
                  let v11 = vertices[GridKey(ix: node.gx + span, iy: node.gy + span)],
                  let v01 = vertices[GridKey(ix: node.gx, iy: node.gy + span)] else { continue }

            let centerPos = (v00.worldPos + v10.worldPos + v11.worldPos + v01.worldPos) * 0.25
            guard let hit = sampleSurfaceHeight(for: centerPos) else { continue }
            let centerDisp = (v00.displacement + v10.displacement + v11.displacement + v01.displacement) * 0.25
            let residual = abs(hit.displacement - centerDisp)
            let splitThreshold: Float = node.level == 0 ? 0.015 : (node.level == 1 ? 0.018 : (node.level == 2 ? 0.022 : 0.028))
            if residual > splitThreshold || (node.level < 2 && hit.depth < 2.2) {
                toSplit.append(idx)
            }
        }

        for idx in toSplit.prefix(40) {
            splitNode(idx) { pos in sampleSurfaceHeight(for: pos)?.displacement }
        }

        // 3. Enforce 2:1 balance (zero T-junctions) + elastic membrane smoothing for unobserved neighbors
        enforceBalance { pos in sampleSurfaceHeight(for: pos)?.displacement }
        applyElasticRelaxation(iterations: 2)

        return buildSingleContinuousRenderData()
    }

    // MARK: - Anchor & Quadtree Construction

    private func initializeAnchor(cameraTransform: simd_float4x4, seedPoints: [SIMD3<Float>]) {
        let camPos = SIMD3<Float>(cameraTransform.columns.3.x, cameraTransform.columns.3.y, cameraTransform.columns.3.z)
        let camForward = simd_normalize(-SIMD3<Float>(cameraTransform.columns.2.x, cameraTransform.columns.2.y, cameraTransform.columns.2.z))
        let camRight = simd_normalize(SIMD3<Float>(cameraTransform.columns.0.x, cameraTransform.columns.0.y, cameraTransform.columns.0.z))
        let camUp = simd_normalize(simd_cross(camRight, camForward))

        // Estimate real surface distance from seedPoints in front of camera, defaulting to 1.25m
        var dists: [Float] = []
        dists.reserveCapacity(seedPoints.count)
        for pt in seedPoints {
            let d = simd_dot(pt - camPos, camForward)
            if d > 0.3 && d < 4.0 { dists.append(d) }
        }
        let targetDist: Float
        if dists.count >= 8 {
            dists.sort()
            targetDist = dists[dists.count / 2]
        } else {
            targetDist = 1.25
        }

        anchorOrigin = camPos + camForward * targetDist
        axisN = -camForward
        axisU = camRight
        axisV = camUp

        let rootSpan = 1 << maxLevel
        nodes.removeAll(keepingCapacity: true)
        leafByCell.removeAll(keepingCapacity: true)
        vertices.removeAll(keepingCapacity: true)

        for ry in 0...rootGridCount {
            for rx in 0...rootGridCount {
                let key = GridKey(ix: rx * rootSpan, iy: ry * rootSpan)
                let wp = positionFor(key: key, displacement: 0)
                vertices[key] = SurfaceVertex(displacement: 0, weight: 0, observations: 0, worldPos: wp)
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
    }

    private func positionFor(key: GridKey, displacement: Float) -> SIMD3<Float> {
        let u = (Float(key.ix) / Float(finestSpan) * 2.0 - 1.0) * halfExtentMeters
        let v = (Float(key.iy) / Float(finestSpan) * 2.0 - 1.0) * halfExtentMeters
        return anchorOrigin + axisU * u + axisV * v + axisN * displacement
    }

    private func findLeafContaining(ix: Int, iy: Int) -> Int? {
        for level in stride(from: maxLevel, through: 0, by: -1) {
            let span = 1 << (maxLevel - level)
            let gx = (ix / span) * span
            let gy = (iy / span) * span
            if let idx = leafByCell[packCell(level: level, gx: gx, gy: gy)] {
                return idx
            }
        }
        return nil
    }

    private func subdivideFromARKitPoints(points: [SIMD3<Float>]) {
        var leafResiduals: [Int: (maxDiff: Float, count: Int)] = [:]
        for pt in points {
            let rel = pt - anchorOrigin
            let u = simd_dot(rel, axisU)
            let v = simd_dot(rel, axisV)
            let h = simd_dot(rel, axisN)
            guard abs(u) < halfExtentMeters, abs(v) < halfExtentMeters, abs(h) <= 2.4 else { continue }

            let ix = max(0, min(finestSpan - 1, Int((u / halfExtentMeters * 0.5 + 0.5) * Float(finestSpan))))
            let iy = max(0, min(finestSpan - 1, Int((v / halfExtentMeters * 0.5 + 0.5) * Float(finestSpan))))
            guard let leafIdx = findLeafContaining(ix: ix, iy: iy) else { continue }
            let n = nodes[leafIdx]
            guard n.level < 3 else { continue } // Let dense MVS handle finest level 4

            let span = 1 << (maxLevel - n.level)
            guard let v00 = vertices[GridKey(ix: n.gx, iy: n.gy)],
                  let v10 = vertices[GridKey(ix: n.gx + span, iy: n.gy)],
                  let v11 = vertices[GridKey(ix: n.gx + span, iy: n.gy + span)],
                  let v01 = vertices[GridKey(ix: n.gx, iy: n.gy + span)] else { continue }
            let avgH = (v00.displacement + v10.displacement + v11.displacement + v01.displacement) * 0.25
            let diff = abs(h - avgH)
            var entry = leafResiduals[leafIdx] ?? (0, 0)
            entry.maxDiff = max(entry.maxDiff, diff)
            entry.count += 1
            leafResiduals[leafIdx] = entry
        }

        var splits: [Int] = []
        for (leafIdx, info) in leafResiduals {
            let lvl = nodes[leafIdx].level
            if (lvl == 0 && info.count >= 2) || (info.count >= 3 && info.maxDiff > 0.025) {
                splits.append(leafIdx)
            }
        }
        for idx in splits.prefix(16) {
            splitNode(idx, sampleDisplacement: nil)
        }
    }

    /// Elastic Laplacian relaxation: gently pulls unobserved vertices to drape smoothly from
    /// observed neighbors so the entire sheet hugs real objects without cliffs or floating flat wings.
    private func applyElasticRelaxation(iterations: Int) {
        guard iterations > 0 else { return }
        // Build neighbor adjacency from active leaf edges
        var neighbors: [GridKey: [GridKey]] = [:]
        for n in nodes where n.isLeaf {
            let span = 1 << (maxLevel - n.level)
            let k00 = GridKey(ix: n.gx, iy: n.gy)
            let k10 = GridKey(ix: n.gx + span, iy: n.gy)
            let k11 = GridKey(ix: n.gx + span, iy: n.gy + span)
            let k01 = GridKey(ix: n.gx, iy: n.gy + span)
            neighbors[k00, default: []].append(contentsOf: [k10, k01])
            neighbors[k10, default: []].append(contentsOf: [k00, k11])
            neighbors[k11, default: []].append(contentsOf: [k10, k01])
            neighbors[k01, default: []].append(contentsOf: [k00, k11])
        }

        for _ in 0..<iterations {
            var nextDisp: [GridKey: Float] = [:]
            for (key, nbs) in neighbors {
                guard let v = vertices[key], !nbs.isEmpty else { continue }
                var sumH: Float = 0
                var sumW: Float = 0
                for nb in nbs {
                    guard let nv = vertices[nb] else { continue }
                    let w: Float = nv.observations > 0 ? 3.0 : 1.0
                    sumH += nv.displacement * w
                    sumW += w
                }
                guard sumW > 0 else { continue }
                let avgH = sumH / sumW
                // Unobserved vertices drape strongly (0.55); observed vertices only get light denoising (0.12)
                let blend: Float = v.observations == 0 ? 0.55 : 0.12
                nextDisp[key] = v.displacement + (avgH - v.displacement) * blend
            }
            for (key, d) in nextDisp {
                guard var v = vertices[key] else { continue }
                v.displacement = d
                v.worldPos = positionFor(key: key, displacement: d)
                vertices[key] = v
            }
        }
    }

    private func splitNode(
        _ idx: Int,
        sampleDisplacement: ((SIMD3<Float>) -> Float?)?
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

        let h00 = vertices[k00]?.displacement ?? 0
        let h20 = vertices[k20]?.displacement ?? 0
        let h22 = vertices[k22]?.displacement ?? 0
        let h02 = vertices[k02]?.displacement ?? 0
        let parentObs = ((vertices[k00]?.observations ?? 0) + (vertices[k20]?.observations ?? 0)
                         + (vertices[k22]?.observations ?? 0) + (vertices[k02]?.observations ?? 0)) > 0 ? 1 : 0

        func ensureVertex(_ key: GridKey, interpDisp: Float) {
            if vertices[key] != nil { return }
            let guessPos = positionFor(key: key, displacement: interpDisp)
            if let sampled = sampleDisplacement?(guessPos) {
                vertices[key] = SurfaceVertex(
                    displacement: sampled,
                    weight: 0.6,
                    observations: 1,
                    worldPos: positionFor(key: key, displacement: sampled)
                )
            } else {
                vertices[key] = SurfaceVertex(
                    displacement: interpDisp,
                    weight: parentObs > 0 ? 0.3 : 0.0,
                    observations: parentObs,
                    worldPos: guessPos
                )
            }
        }

        ensureVertex(GridKey(ix: node.gx + half, iy: node.gy), interpDisp: (h00 + h20) * 0.5)
        ensureVertex(GridKey(ix: node.gx + span, iy: node.gy + half), interpDisp: (h20 + h22) * 0.5)
        ensureVertex(GridKey(ix: node.gx + half, iy: node.gy + span), interpDisp: (h02 + h22) * 0.5)
        ensureVertex(GridKey(ix: node.gx, iy: node.gy + half), interpDisp: (h00 + h02) * 0.5)
        ensureVertex(GridKey(ix: node.gx + half, iy: node.gy + half), interpDisp: (h00 + h20 + h22 + h02) * 0.25)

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

    private func enforceBalance(sampleDisplacement: ((SIMD3<Float>) -> Float?)?) {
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
                    splitNode(sIdx, sampleDisplacement: sampleDisplacement)
                    changed = true
                }
            }
        }
    }

    // MARK: - Single Unbroken Continuous Mesh Export (Zero Deleted Edges, Zero Fragments)

    private func buildSingleContinuousRenderData() -> MeshRenderData {
        var fillVerts: [SIMD4<Float>] = []
        var edgeVerts: [SIMD4<Float>] = []
        let activeLeaves = nodes.indices.filter { nodes[$0].isLeaf }
        fillVerts.reserveCapacity(activeLeaves.count * 12)
        edgeVerts.reserveCapacity(activeLeaves.count * 18)

        var maxL = 0
        var coveredLeaves = 0

        func vertex4(_ key: GridKey) -> SIMD4<Float>? {
            guard let v = vertices[key] else { return nil }
            let cov = min(1.0, Float(v.observations) / 3.0)
            return SIMD4<Float>(v.worldPos.x, v.worldPos.y, v.worldPos.z, cov)
        }

        func emitTri(_ a: SIMD4<Float>, _ b: SIMD4<Float>, _ c: SIMD4<Float>) {
            fillVerts.append(a); fillVerts.append(b); fillVerts.append(c)
            edgeVerts.append(a); edgeVerts.append(b)
            edgeVerts.append(b); edgeVerts.append(c)
            edgeVerts.append(c); edgeVerts.append(a)
        }

        for idx in activeLeaves {
            let n = nodes[idx]
            if n.level > maxL { maxL = n.level }
            let span = 1 << (maxLevel - n.level)
            let half = span >> 1

            guard let vBL = vertex4(GridKey(ix: n.gx, iy: n.gy)),
                  let vBR = vertex4(GridKey(ix: n.gx + span, iy: n.gy)),
                  let vTR = vertex4(GridKey(ix: n.gx + span, iy: n.gy + span)),
                  let vTL = vertex4(GridKey(ix: n.gx, iy: n.gy + span)) else { continue }

            if (vBL.w + vBR.w + vTR.w + vTL.w) >= 1.5 {
                coveredLeaves += 1
            }

            let mB = half > 0 ? vertex4(GridKey(ix: n.gx + half, iy: n.gy)) : nil
            let mR = half > 0 ? vertex4(GridKey(ix: n.gx + span, iy: n.gy + half)) : nil
            let mT = half > 0 ? vertex4(GridKey(ix: n.gx + half, iy: n.gy + span)) : nil
            let mL = half > 0 ? vertex4(GridKey(ix: n.gx, iy: n.gy + half)) : nil

            if mB == nil && mR == nil && mT == nil && mL == nil {
                emitTri(vBL, vBR, vTR)
                emitTri(vBL, vTR, vTL)
            } else {
                // Restricted quadtree fan prevents any T-junction cracks
                let center = (vBL + vBR + vTR + vTL) * 0.25
                var ring: [SIMD4<Float>] = [vBL]
                if let mB { ring.append(mB) }
                ring.append(vBR)
                if let mR { ring.append(mR) }
                ring.append(vTR)
                if let mT { ring.append(mT) }
                ring.append(vTL)
                if let mL { ring.append(mL) }
                for i in 0..<ring.count {
                    emitTri(center, ring[i], ring[(i + 1) % ring.count])
                }
            }
        }

        let ratio = activeLeaves.isEmpty ? 0 : Float(coveredLeaves) / Float(activeLeaves.count)
        return MeshRenderData(
            fillVertices: fillVerts,
            edgeVertices: edgeVerts,
            activeLeafCount: activeLeaves.count,
            maxRefinedLevel: maxL,
            coverageRatio: ratio
        )
    }

    private func packCell(level: Int, gx: Int, gy: Int) -> UInt64 {
        (UInt64(level) << 32) | (UInt64(gx) << 16) | UInt64(gy)
    }
}

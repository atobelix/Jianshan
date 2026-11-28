import Foundation
import simd
import JianshanDomain

/// Geometry post-processor for 3D Surface Nets meshes (RFC v2.0 §5.3.4, Review S3.3):
/// 1. Connected-component pruning (removes floating noise shards while keeping valid multi-object components).
/// 2. Crease-preserving Taubin smoothing (protects sharp edges with dihedral > 40°).
/// 3. Boundary & crease-constrained QEM (Quadric Error Metrics) edge-collapse decimation
///    so flat desks/walls merge cleanly while monitor frames and keyboard edges remain crisp.
public enum MeshPostProcessor {

    public static func cleanAndSmooth(
        _ mesh: TerrainMesh,
        smoothingIterations: Int = 5,
        minComponentTriangles: Int = 24,
        targetTriangles: Int? = nil
    ) -> TerrainMesh {
        guard !mesh.vertices.isEmpty, !mesh.triangles.isEmpty else { return mesh }
        let pruned = pruneSmallComponents(mesh, minTriangleCount: minComponentTriangles, keepFractionOfLargest: 0.015)
        let smoothed = creasePreservingTaubinSmooth(pruned, iterations: smoothingIterations, lambda: 0.45, mu: -0.47)
        if let target = targetTriangles, smoothed.triangles.count > target {
            return decimateQEM(smoothed, targetTriangleCount: target)
        }
        return smoothed
    }

    // MARK: - 1. Connected Component Pruning

    public static func pruneSmallComponents(
        _ mesh: TerrainMesh,
        minTriangleCount: Int = 24,
        keepFractionOfLargest: Double = 0.015
    ) -> TerrainMesh {
        let triCount = mesh.triangles.count
        guard triCount > minTriangleCount else { return mesh }

        var vertToTris = [[Int]](repeating: [], count: mesh.vertices.count)
        for (ti, t) in mesh.triangles.enumerated() {
            if t.0 < mesh.vertices.count { vertToTris[t.0].append(ti) }
            if t.1 < mesh.vertices.count { vertToTris[t.1].append(ti) }
            if t.2 < mesh.vertices.count { vertToTris[t.2].append(ti) }
        }

        var visited = [Bool](repeating: false, count: triCount)
        var components: [[Int]] = []
        var queue: [Int] = []
        queue.reserveCapacity(1024)

        for start in 0..<triCount where !visited[start] {
            visited[start] = true
            queue.removeAll(keepingCapacity: true)
            queue.append(start)
            var comp: [Int] = []
            var head = 0
            while head < queue.count {
                let curr = queue[head]
                head += 1
                comp.append(curr)
                let t = mesh.triangles[curr]
                for v in [t.0, t.1, t.2] where v < vertToTris.count {
                    for nb in vertToTris[v] where !visited[nb] {
                        visited[nb] = true
                        queue.append(nb)
                    }
                }
            }
            components.append(comp)
        }

        guard let largest = components.map(\.count).max(), largest > 0 else { return mesh }
        let threshold = max(minTriangleCount, Int(Double(largest) * keepFractionOfLargest))

        var keptTris: [(Int, Int, Int)] = []
        keptTris.reserveCapacity(triCount)
        for comp in components where comp.count >= threshold || comp.count == largest {
            for ti in comp { keptTris.append(mesh.triangles[ti]) }
        }
        guard !keptTris.isEmpty else { return mesh }
        return compactVertices(vertices: mesh.vertices, colors: mesh.vertexColors, triangles: keptTris)
    }

    // MARK: - 2. Crease-Preserving Taubin Smoothing

    public static func creasePreservingTaubinSmooth(
        _ mesh: TerrainMesh,
        iterations: Int = 5,
        lambda: Float = 0.45,
        mu: Float = -0.47
    ) -> TerrainMesh {
        let vCount = mesh.vertices.count
        guard vCount > 3, !mesh.triangles.isEmpty, iterations > 0 else { return mesh }

        var positions = mesh.vertices.map { SIMD3<Float>(Float($0[0]), Float($0[1]), Float($0[2])) }
        var neighbors = [Set<Int>](repeating: [], count: vCount)
        struct EdgeKey: Hashable { let a: Int; let b: Int }
        var edgeTris: [EdgeKey: [Int]] = [:]

        var faceNormals = [SIMD3<Float>](repeating: SIMD3<Float>(0, 1, 0), count: mesh.triangles.count)
        for (ti, t) in mesh.triangles.enumerated() {
            guard t.0 < vCount, t.1 < vCount, t.2 < vCount else { continue }
            neighbors[t.0].insert(t.1); neighbors[t.0].insert(t.2)
            neighbors[t.1].insert(t.0); neighbors[t.1].insert(t.2)
            neighbors[t.2].insert(t.0); neighbors[t.2].insert(t.1)

            let n = simd_cross(positions[t.1] - positions[t.0], positions[t.2] - positions[t.0])
            let l = simd_length(n)
            if l > 1e-7 { faceNormals[ti] = n / l }
            for (u, v) in [(t.0, t.1), (t.1, t.2), (t.2, t.0)] {
                edgeTris[EdgeKey(a: min(u, v), b: max(u, v)), default: []].append(ti)
            }
        }

        // Identify boundary vertices and sharp crease vertices (dihedral > 40° -> cos < 0.766)
        var weightScale = [Float](repeating: 1.0, count: vCount)
        for (edge, tris) in edgeTris {
            if tris.count == 1 {
                weightScale[edge.a] = min(weightScale[edge.a], 0.15)
                weightScale[edge.b] = min(weightScale[edge.b], 0.15)
            } else if tris.count == 2 {
                let c = simd_dot(faceNormals[tris[0]], faceNormals[tris[1]])
                if c < 0.766 {
                    weightScale[edge.a] = min(weightScale[edge.a], 0.25)
                    weightScale[edge.b] = min(weightScale[edge.b], 0.25)
                }
            }
        }

        let adj = neighbors.map { Array($0) }
        var buffer = positions
        for _ in 0..<iterations {
            for factor in [lambda, mu] {
                for i in 0..<vCount {
                    let nbs = adj[i]
                    guard !nbs.isEmpty else { continue }
                    var avg = SIMD3<Float>.zero
                    for nb in nbs { avg += positions[nb] }
                    avg /= Float(nbs.count)
                    buffer[i] = positions[i] + (avg - positions[i]) * (factor * weightScale[i])
                }
                swap(&positions, &buffer)
            }
        }

        let outVerts = positions.map { [Double($0.x), Double($0.y), Double($0.z)] }
        return TerrainMesh(vertices: outVerts, triangles: mesh.triangles, vertexColors: mesh.vertexColors)
    }

    // MARK: - 3. Boundary & Crease-Constrained QEM Decimation (Review S3.3)

    /// Symmetric 4x4 Quadric error matrix stored in 10 doubles (upper triangle).
    private struct Quadric {
        var m00 = 0.0, m01 = 0.0, m02 = 0.0, m03 = 0.0
        var m11 = 0.0, m12 = 0.0, m13 = 0.0
        var m22 = 0.0, m23 = 0.0, m33 = 0.0

        mutating func addPlane(a: Double, b: Double, c: Double, d: Double, weight: Double = 1.0) {
            m00 += weight * a * a; m01 += weight * a * b; m02 += weight * a * c; m03 += weight * a * d
            m11 += weight * b * b; m12 += weight * b * c; m13 += weight * b * d
            m22 += weight * c * c; m23 += weight * c * d; m33 += weight * d * d
        }

        static func + (l: Quadric, r: Quadric) -> Quadric {
            Quadric(
                m00: l.m00 + r.m00, m01: l.m01 + r.m01, m02: l.m02 + r.m02, m03: l.m03 + r.m03,
                m11: l.m11 + r.m11, m12: l.m12 + r.m12, m13: l.m13 + r.m13,
                m22: l.m22 + r.m22, m23: l.m23 + r.m23, m33: l.m33 + r.m33
            )
        }

        func evaluate(_ p: SIMD3<Double>) -> Double {
            let x = p.x, y = p.y, z = p.z
            let val = m00 * x * x + 2 * m01 * x * y + 2 * m02 * x * z + 2 * m03 * x
                    + m11 * y * y + 2 * m12 * y * z + 2 * m13 * y
                    + m22 * z * z + 2 * m23 * z + m33
            return max(0.0, val)
        }
    }

    public static func decimateQEM(_ mesh: TerrainMesh, targetTriangleCount: Int) -> TerrainMesh {
        var current = mesh
        let target = max(100, targetTriangleCount)
        guard current.triangles.count > target else { return current }

        // Multi-round topology-safe QEM:
        // - At most one collapse per vertex per round (prevents union-find chain explosions & vertex teleportation).
        // - Strict incident-triangle normal-flip guard (`dot(oldN, newN) >= 0.25`) prevents shattered/folded faces.
        for _ in 0..<4 {
            let tCount = current.triangles.count
            guard tCount > target else { break }
            let next = decimateQEMSingleRound(current, targetTriangleCount: target)
            if next.triangles.count >= tCount - max(10, tCount / 100) {
                current = next
                break
            }
            current = next
        }
        return current
    }

    private static func decimateQEMSingleRound(_ mesh: TerrainMesh, targetTriangleCount: Int) -> TerrainMesh {
        let vCount = mesh.vertices.count
        let tCount = mesh.triangles.count
        guard tCount > targetTriangleCount else { return mesh }

        var positions = mesh.vertices.map { SIMD3<Double>($0[0], $0[1], $0[2]) }
        var quadrics = [Quadric](repeating: Quadric(), count: vCount)
        var faceNormals = [SIMD3<Double>](repeating: SIMD3<Double>(0, 1, 0), count: tCount)
        var vertToTris = [[Int]](repeating: [], count: vCount)

        struct EdgeKey: Hashable { let a: Int; let b: Int }
        var edgeTris: [EdgeKey: [Int]] = [:]
        edgeTris.reserveCapacity(tCount * 2)

        for (ti, t) in mesh.triangles.enumerated() {
            guard t.0 < vCount, t.1 < vCount, t.2 < vCount else { continue }
            vertToTris[t.0].append(ti)
            vertToTris[t.1].append(ti)
            vertToTris[t.2].append(ti)
            let p0 = positions[t.0], p1 = positions[t.1], p2 = positions[t.2]
            let rawN = simd_cross(p1 - p0, p2 - p0)
            let area2 = simd_length(rawN)
            guard area2 > 1e-10 else { continue }
            let n = rawN / area2
            faceNormals[ti] = n
            let d = -simd_dot(n, p0)
            quadrics[t.0].addPlane(a: n.x, b: n.y, c: n.z, d: d)
            quadrics[t.1].addPlane(a: n.x, b: n.y, c: n.z, d: d)
            quadrics[t.2].addPlane(a: n.x, b: n.y, c: n.z, d: d)
            for (u, v) in [(t.0, t.1), (t.1, t.2), (t.2, t.0)] {
                edgeTris[EdgeKey(a: min(u, v), b: max(u, v)), default: []].append(ti)
            }
        }

        // Compute median edge length to bound maximum collapse span
        var edgeLengths: [Double] = []
        edgeLengths.reserveCapacity(edgeTris.count)
        for edge in edgeTris.keys {
            edgeLengths.append(simd_distance(positions[edge.a], positions[edge.b]))
        }
        edgeLengths.sort()
        let medianEdge = edgeLengths.isEmpty ? 0.05 : edgeLengths[edgeLengths.count / 2]
        let maxCollapseLen = max(0.06, medianEdge * 3.5)

        // Add perpendicular penalty planes on open boundaries (w=100) and sharp creases >40° (w=25)
        for (edge, tris) in edgeTris {
            let p0 = positions[edge.a], p1 = positions[edge.b]
            let eDir = p1 - p0
            guard simd_length(eDir) > 1e-7 else { continue }
            if tris.count == 1 {
                let fn = faceNormals[tris[0]]
                let perp = simd_cross(eDir, fn)
                let plen = simd_length(perp)
                if plen > 1e-7 {
                    let pn = perp / plen
                    let d = -simd_dot(pn, p0)
                    quadrics[edge.a].addPlane(a: pn.x, b: pn.y, c: pn.z, d: d, weight: 100.0)
                    quadrics[edge.b].addPlane(a: pn.x, b: pn.y, c: pn.z, d: d, weight: 100.0)
                }
            } else if tris.count == 2 {
                let cosD = simd_dot(faceNormals[tris[0]], faceNormals[tris[1]])
                if cosD < 0.766 {
                    let avgN = simd_normalize(faceNormals[tris[0]] + faceNormals[tris[1]])
                    let perp = simd_cross(eDir, avgN)
                    let plen = simd_length(perp)
                    if plen > 1e-7 {
                        let pn = perp / plen
                        let d = -simd_dot(pn, p0)
                        quadrics[edge.a].addPlane(a: pn.x, b: pn.y, c: pn.z, d: d, weight: 25.0)
                        quadrics[edge.b].addPlane(a: pn.x, b: pn.y, c: pn.z, d: d, weight: 25.0)
                    }
                }
            }
        }

        // Score candidate edges using current positions
        var candidates: [(a: Int, b: Int, cost: Double, pos: SIMD3<Double>)] = []
        candidates.reserveCapacity(edgeTris.count)
        for edge in edgeTris.keys {
            let pA = positions[edge.a], pB = positions[edge.b]
            guard simd_distance(pA, pB) <= maxCollapseLen else { continue }
            let q = quadrics[edge.a] + quadrics[edge.b]
            let pMid = (pA + pB) * 0.5
            let cA = q.evaluate(pA), cB = q.evaluate(pB), cM = q.evaluate(pMid)
            if cM <= cA && cM <= cB {
                candidates.append((edge.a, edge.b, cM, pMid))
            } else if cA <= cB {
                candidates.append((edge.a, edge.b, cA, pA))
            } else {
                candidates.append((edge.a, edge.b, cB, pB))
            }
        }
        candidates.sort { $0.cost < $1.cost }

        // Independent-set collapse: each vertex (and its 1-ring) participates in at most 1 collapse per round
        var locked = [Bool](repeating: false, count: vCount)
        var remap = Array(0..<vCount)
        var remainingTris = tCount

        func causesNormalFlip(vKeep: Int, vDrop: Int, newPos: SIMD3<Double>) -> Bool {
            for vCheck in [vKeep, vDrop] {
                for ti in vertToTris[vCheck] {
                    let t = mesh.triangles[ti]
                    // Triangles containing BOTH vKeep and vDrop are deleted by this collapse
                    let hasKeep = (t.0 == vKeep || t.1 == vKeep || t.2 == vKeep)
                    let hasDrop = (t.0 == vDrop || t.1 == vDrop || t.2 == vDrop)
                    if hasKeep && hasDrop { continue }
                    let oldN = faceNormals[ti]
                    let p0 = (t.0 == vKeep || t.0 == vDrop) ? newPos : positions[t.0]
                    let p1 = (t.1 == vKeep || t.1 == vDrop) ? newPos : positions[t.1]
                    let p2 = (t.2 == vKeep || t.2 == vDrop) ? newPos : positions[t.2]
                    let rawN = simd_cross(p1 - p0, p2 - p0)
                    let area2 = simd_length(rawN)
                    if area2 < 1e-9 { return true }
                    if simd_dot(rawN / area2, oldN) < 0.25 { return true }
                }
            }
            return false
        }

        for cand in candidates {
            if remainingTris <= targetTriangleCount { break }
            let a = cand.a, b = cand.b
            if locked[a] || locked[b] { continue }
            if causesNormalFlip(vKeep: a, vDrop: b, newPos: cand.pos) { continue }

            remap[b] = a
            positions[a] = cand.pos
            locked[a] = true
            locked[b] = true
            // Lock 1-ring neighbors so adjacent triangles' vertices stay exact during this round
            for ti in vertToTris[a] {
                let t = mesh.triangles[ti]
                locked[t.0] = true; locked[t.1] = true; locked[t.2] = true
            }
            for ti in vertToTris[b] {
                let t = mesh.triangles[ti]
                locked[t.0] = true; locked[t.1] = true; locked[t.2] = true
            }
            remainingTris -= 2
        }

        var remappedTris: [(Int, Int, Int)] = []
        remappedTris.reserveCapacity(max(targetTriangleCount, 128))
        for t in mesh.triangles {
            let a = remap[t.0], b = remap[t.1], c = remap[t.2]
            if a != b && b != c && c != a {
                remappedTris.append((a, b, c))
            }
        }
        let outVerts = positions.map { [$0.x, $0.y, $0.z] }
        return compactVertices(vertices: outVerts, colors: mesh.vertexColors, triangles: remappedTris)
    }

    private static func compactVertices(
        vertices: [[Double]],
        colors: [[UInt8]],
        triangles: [(Int, Int, Int)]
    ) -> TerrainMesh {
        let hasColor = colors.count == vertices.count
        var oldToNew = [Int](repeating: -1, count: vertices.count)
        var newVerts: [[Double]] = []
        var newColors: [[UInt8]] = []
        var newTris: [(Int, Int, Int)] = []
        newTris.reserveCapacity(triangles.count)

        func remap(_ idx: Int) -> Int {
            if oldToNew[idx] >= 0 { return oldToNew[idx] }
            let n = newVerts.count
            oldToNew[idx] = n
            newVerts.append(vertices[idx])
            if hasColor { newColors.append(colors[idx]) }
            return n
        }

        for t in triangles where t.0 < vertices.count && t.1 < vertices.count && t.2 < vertices.count {
            newTris.append((remap(t.0), remap(t.1), remap(t.2)))
        }
        return TerrainMesh(vertices: newVerts, triangles: newTris, vertexColors: newColors)
    }
}

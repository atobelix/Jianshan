import Foundation
import simd
import JianshanDomain

/// Exact ray-mesh hit returned by `MeshBVH`.
public struct BVHRayHit: Sendable, Equatable {
    public let distance: Float
    public let position: SIMD3<Float>
    public let normal: SIMD3<Float>
    public let triangleIndex: Int
}

/// Fast median-split Bounding Volume Hierarchy for exact Möller–Trumbore ray-triangle intersection
/// and vertex/edge snapping (RFC v2.0 §5.5.2, Review Item H).
/// Replaces heavy/inaccurate RealityKit collision-shape hit testing for both OrbitCamera pivot snapping
/// and crosshair precision measurement.
public final class MeshBVH: @unchecked Sendable {
    private struct Node {
        var bMin: SIMD3<Float>
        var bMax: SIMD3<Float>
        var leftFirst: Int   // if count > 0: first tri index in `triOrder`; else left child node index
        var count: Int       // > 0 means leaf node
    }

    private let vertices: [SIMD3<Float>]
    private let triangles: [(Int, Int, Int)]
    private var triOrder: [Int]
    private var nodes: [Node] = []

    public init(mesh: TerrainMesh) {
        self.vertices = mesh.vertices.map { v in
            v.count >= 3 ? SIMD3<Float>(Float(v[0]), Float(v[1]), Float(v[2])) : .zero
        }
        self.triangles = mesh.triangles
        self.triOrder = Array(0..<mesh.triangles.count)
        guard !triangles.isEmpty else { return }

        var centroids = [SIMD3<Float>](repeating: .zero, count: triangles.count)
        for i in triangles.indices {
            let t = triangles[i]
            if t.0 < vertices.count && t.1 < vertices.count && t.2 < vertices.count {
                centroids[i] = (vertices[t.0] + vertices[t.1] + vertices[t.2]) / 3.0
            }
        }
        nodes.reserveCapacity(triangles.count * 2)
        nodes.append(Node(bMin: .zero, bMax: .zero, leftFirst: 0, count: triangles.count))
        updateBounds(nodeIdx: 0)
        subdivide(nodeIdx: 0, centroids: centroids)
    }

    public func raycast(origin: SIMD3<Float>, direction: SIMD3<Float>, maxDistance: Float = 100.0) -> BVHRayHit? {
        guard !nodes.isEmpty else { return nil }
        let dir = simd_normalize(direction)
        let invDir = SIMD3<Float>(
            abs(dir.x) > 1e-8 ? 1.0 / dir.x : 1e8,
            abs(dir.y) > 1e-8 ? 1.0 / dir.y : 1e8,
            abs(dir.z) > 1e-8 ? 1.0 / dir.z : 1e8
        )

        var bestDist = maxDistance
        var bestHit: BVHRayHit?
        var stack: [Int] = [0]
        stack.reserveCapacity(64)

        while let nIdx = stack.popLast() {
            let node = nodes[nIdx]
            guard intersectAABB(origin: origin, invDir: invDir, bMin: node.bMin, bMax: node.bMax, maxT: bestDist) else {
                continue
            }
            if node.count > 0 {
                for i in node.leftFirst..<(node.leftFirst + node.count) {
                    let ti = triOrder[i]
                    let t = triangles[ti]
                    guard t.0 < vertices.count, t.1 < vertices.count, t.2 < vertices.count else { continue }
                    if let hit = intersectTriangle(
                        origin: origin, dir: dir,
                        v0: vertices[t.0], v1: vertices[t.1], v2: vertices[t.2],
                        triIdx: ti, maxT: bestDist
                    ) {
                        bestDist = hit.distance
                        bestHit = hit
                    }
                }
            } else {
                stack.append(node.leftFirst)
                stack.append(node.leftFirst + 1)
            }
        }
        return bestHit
    }

    /// Snaps a hit point to the nearest triangle vertex if within `snapRadiusMeters` (for ruler endpoint precision).
    public func snapToNearestVertex(hit: BVHRayHit, snapRadiusMeters: Float = 0.015) -> SIMD3<Float> {
        guard hit.triangleIndex >= 0 && hit.triangleIndex < triangles.count else { return hit.position }
        let t = triangles[hit.triangleIndex]
        let cands = [t.0, t.1, t.2].filter { $0 < vertices.count }.map { vertices[$0] }
        var best = hit.position
        var bestD = snapRadiusMeters
        for v in cands {
            let d = simd_distance(v, hit.position)
            if d < bestD {
                bestD = d
                best = v
            }
        }
        return best
    }

    private func updateBounds(nodeIdx: Int) {
        var bMin = SIMD3<Float>(repeating: Float.greatestFiniteMagnitude)
        var bMax = SIMD3<Float>(repeating: -Float.greatestFiniteMagnitude)
        let n = nodes[nodeIdx]
        for i in n.leftFirst..<(n.leftFirst + n.count) {
            let t = triangles[triOrder[i]]
            if t.0 < vertices.count { bMin = simd_min(bMin, vertices[t.0]); bMax = simd_max(bMax, vertices[t.0]) }
            if t.1 < vertices.count { bMin = simd_min(bMin, vertices[t.1]); bMax = simd_max(bMax, vertices[t.1]) }
            if t.2 < vertices.count { bMin = simd_min(bMin, vertices[t.2]); bMax = simd_max(bMax, vertices[t.2]) }
        }
        nodes[nodeIdx].bMin = bMin
        nodes[nodeIdx].bMax = bMax
    }

    private func subdivide(nodeIdx: Int, centroids: [SIMD3<Float>]) {
        let n = nodes[nodeIdx]
        guard n.count > 4 else { return }
        let ext = n.bMax - n.bMin
        let axis = (ext.x >= ext.y && ext.x >= ext.z) ? 0 : (ext.y >= ext.z ? 1 : 2)
        let splitPos = (n.bMin[axis] + n.bMax[axis]) * 0.5

        var i = n.leftFirst
        var j = n.leftFirst + n.count - 1
        while i <= j {
            if centroids[triOrder[i]][axis] < splitPos {
                i += 1
            } else {
                triOrder.swapAt(i, j)
                j -= 1
            }
        }
        var leftCount = i - n.leftFirst
        if leftCount == 0 || leftCount == n.count {
            leftCount = n.count / 2
        }

        let leftIdx = nodes.count
        let rightIdx = leftIdx + 1
        nodes.append(Node(bMin: .zero, bMax: .zero, leftFirst: n.leftFirst, count: leftCount))
        nodes.append(Node(bMin: .zero, bMax: .zero, leftFirst: n.leftFirst + leftCount, count: n.count - leftCount))
        nodes[nodeIdx].leftFirst = leftIdx
        nodes[nodeIdx].count = 0

        updateBounds(nodeIdx: leftIdx)
        updateBounds(nodeIdx: rightIdx)
        subdivide(nodeIdx: leftIdx, centroids: centroids)
        subdivide(nodeIdx: rightIdx, centroids: centroids)
    }

    @inline(__always)
    private func intersectAABB(
        origin: SIMD3<Float>,
        invDir: SIMD3<Float>,
        bMin: SIMD3<Float>,
        bMax: SIMD3<Float>,
        maxT: Float
    ) -> Bool {
        let t0 = (bMin - origin) * invDir
        let t1 = (bMax - origin) * invDir
        let tMin = simd_min(t0, t1)
        let tMax = simd_max(t0, t1)
        let enter = max(max(tMin.x, tMin.y), max(tMin.z, 0.0))
        let exit = min(min(tMax.x, tMax.y), min(tMax.z, maxT))
        return exit >= enter
    }

    @inline(__always)
    private func intersectTriangle(
        origin: SIMD3<Float>,
        dir: SIMD3<Float>,
        v0: SIMD3<Float>,
        v1: SIMD3<Float>,
        v2: SIMD3<Float>,
        triIdx: Int,
        maxT: Float
    ) -> BVHRayHit? {
        let e1 = v1 - v0
        let e2 = v2 - v0
        let h = simd_cross(dir, e2)
        let a = simd_dot(e1, h)
        if abs(a) < 1e-7 { return nil }
        let f = 1.0 / a
        let s = origin - v0
        let u = f * simd_dot(s, h)
        if u < 0.0 || u > 1.0 { return nil }
        let q = simd_cross(s, e1)
        let v = f * simd_dot(dir, q)
        if v < 0.0 || u + v > 1.0 { return nil }
        let t = f * simd_dot(e2, q)
        guard t > 1e-4 && t < maxT else { return nil }
        let rawN = simd_cross(e1, e2)
        let nLen = simd_length(rawN)
        let n = nLen > 1e-6 ? (rawN / nLen) : SIMD3<Float>(0, 1, 0)
        return BVHRayHit(distance: t, position: origin + dir * t, normal: n, triangleIndex: triIdx)
    }
}

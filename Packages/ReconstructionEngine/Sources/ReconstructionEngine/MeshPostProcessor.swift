import Foundation
import simd
import JianshanDomain

/// Geometry cleanup & fairing pipeline for 3D Surface Nets meshes:
/// 1. Connected-component pruning to remove disconnected floating noise shards.
/// 2. Taubin volume-preserving smoothing (lambda > 0, mu < -lambda) to remove voxel
///    stair-stepping while keeping flat desks, walls, and sharp edges crisp without shrinkage.
public enum MeshPostProcessor {

    public static func cleanAndSmooth(
        _ mesh: TerrainMesh,
        smoothingIterations: Int = 4,
        minComponentTriangles: Int = 12,
        minFractionOfLargest: Double = 0.015
    ) -> TerrainMesh {
        let pruned = pruneSmallComponents(
            mesh,
            minComponentTriangles: minComponentTriangles,
            minFractionOfLargest: minFractionOfLargest
        )
        return taubinSmooth(pruned, iterations: smoothingIterations)
    }

    /// Removes isolated floating triangle islands using BFS over vertex-sharing adjacency.
    public static func pruneSmallComponents(
        _ mesh: TerrainMesh,
        minComponentTriangles: Int = 12,
        minFractionOfLargest: Double = 0.015
    ) -> TerrainMesh {
        let triCount = mesh.triangles.count
        guard triCount > minComponentTriangles else { return mesh }

        var vertToTris = [[Int]](repeating: [], count: mesh.vertices.count)
        for (ti, t) in mesh.triangles.enumerated() {
            if t.0 < vertToTris.count { vertToTris[t.0].append(ti) }
            if t.1 < vertToTris.count { vertToTris[t.1].append(ti) }
            if t.2 < vertToTris.count { vertToTris[t.2].append(ti) }
        }

        var visited = [Bool](repeating: false, count: triCount)
        var components: [[Int]] = []
        var queue: [Int] = []
        queue.reserveCapacity(1024)

        for start in 0..<triCount where !visited[start] {
            visited[start] = true
            queue.removeAll(keepingCapacity: true)
            queue.append(start)
            var head = 0
            while head < queue.count {
                let cur = queue[head]
                head += 1
                let t = mesh.triangles[cur]
                for v in [t.0, t.1, t.2] where v < vertToTris.count {
                    for nb in vertToTris[v] where !visited[nb] {
                        visited[nb] = true
                        queue.append(nb)
                    }
                }
            }
            components.append(queue)
        }

        guard let largestCount = components.map(\.count).max(), largestCount > 0 else { return mesh }
        let threshold = max(minComponentTriangles, Int(Double(largestCount) * minFractionOfLargest))

        var keptTris: [(Int, Int, Int)] = []
        keptTris.reserveCapacity(triCount)
        for comp in components where comp.count >= threshold || comp.count == largestCount {
            for ti in comp {
                keptTris.append(mesh.triangles[ti])
            }
        }
        guard !keptTris.isEmpty else { return mesh }

        // Compact unused vertices while preserving RGB colors
        var remap = [Int](repeating: -1, count: mesh.vertices.count)
        var newVerts: [[Double]] = []
        var newColors: [[UInt8]] = []
        let hasRGB = mesh.hasRGBColors
        newVerts.reserveCapacity(mesh.vertices.count)
        if hasRGB { newColors.reserveCapacity(mesh.vertices.count) }

        func mapIndex(_ old: Int) -> Int {
            if remap[old] >= 0 { return remap[old] }
            let idx = newVerts.count
            remap[old] = idx
            newVerts.append(mesh.vertices[old])
            if hasRGB { newColors.append(mesh.vertexColors[old]) }
            return idx
        }

        var remappedTris: [(Int, Int, Int)] = []
        remappedTris.reserveCapacity(keptTris.count)
        for t in keptTris {
            remappedTris.append((mapIndex(t.0), mapIndex(t.1), mapIndex(t.2)))
        }

        return TerrainMesh(
            vertices: newVerts,
            triangles: remappedTris,
            vertexColors: newColors,
            gridWidth: nil,
            gridHeight: nil
        )
    }

    /// Volume-preserving Taubin smoothing (alternating +lambda shrink and -mu inflate passes).
    public static func taubinSmooth(
        _ mesh: TerrainMesh,
        iterations: Int = 4,
        lambda: Double = 0.50,
        mu: Double = -0.53
    ) -> TerrainMesh {
        let vCount = mesh.vertices.count
        guard vCount > 3, !mesh.triangles.isEmpty, iterations > 0 else { return mesh }

        // Build 1-ring neighbor list
        var neighborSets = [Set<Int>](repeating: [], count: vCount)
        for t in mesh.triangles {
            guard t.0 < vCount, t.1 < vCount, t.2 < vCount else { continue }
            neighborSets[t.0].insert(t.1); neighborSets[t.0].insert(t.2)
            neighborSets[t.1].insert(t.0); neighborSets[t.1].insert(t.2)
            neighborSets[t.2].insert(t.0); neighborSets[t.2].insert(t.1)
        }
        let neighbors = neighborSets.map(Array.init)

        var pts = mesh.vertices.map { SIMD3<Double>($0[0], $0[1], $0[2]) }
        var nextPts = pts

        func laplacianPass(factor: Double) {
            for i in 0..<vCount {
                let nbs = neighbors[i]
                guard !nbs.isEmpty else {
                    nextPts[i] = pts[i]
                    continue
                }
                var sum = SIMD3<Double>(0, 0, 0)
                for nb in nbs { sum += pts[nb] }
                let avg = sum / Double(nbs.count)
                nextPts[i] = pts[i] + factor * (avg - pts[i])
            }
            swap(&pts, &nextPts)
        }

        for _ in 0..<iterations {
            laplacianPass(factor: lambda)
            laplacianPass(factor: mu)
        }

        let smoothedVerts = pts.map { [$0.x, $0.y, $0.z] }
        return TerrainMesh(
            vertices: smoothedVerts,
            triangles: mesh.triangles,
            vertexColors: mesh.vertexColors,
            gridWidth: mesh.gridWidth,
            gridHeight: mesh.gridHeight
        )
    }
}

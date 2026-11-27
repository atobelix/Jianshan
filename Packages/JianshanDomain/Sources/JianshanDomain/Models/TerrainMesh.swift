import Foundation

/// Single-source-of-truth 3D terrain mesh representation shared across storage, reconstruction, and rendering.
public struct TerrainMesh: Sendable, Equatable {
    /// 3D vertices `[x, y, z]` (in local meters or projected `(E, N, H_ortho)`).
    public var vertices: [[Double]]
    /// Zero-based triangle vertex indices `(i0, i1, i2)`.
    public var triangles: [(Int, Int, Int)]

    public init(vertices: [[Double]], triangles: [(Int, Int, Int)] = []) {
        self.vertices = vertices
        self.triangles = triangles
    }

    public static func == (lhs: TerrainMesh, rhs: TerrainMesh) -> Bool {
        guard lhs.vertices == rhs.vertices, lhs.triangles.count == rhs.triangles.count else {
            return false
        }
        for i in 0..<lhs.triangles.count {
            if lhs.triangles[i] != rhs.triangles[i] { return false }
        }
        return true
    }

    /// Returns `(minZ, maxZ)` over all vertices (using `axis` index: 2 for Z-up geodetic, 1 for Y-up RealityKit).
    public func elevationRange(axis: Int = 2) -> (min: Double, max: Double)? {
        guard !vertices.isEmpty else { return nil }
        var lo = Double.infinity
        var hi = -Double.infinity
        for v in vertices where v.count > axis {
            lo = min(lo, v[axis])
            hi = max(hi, v[axis])
        }
        return lo.isFinite && hi.isFinite ? (lo, hi) : nil
    }

    /// Applies a Umeyama 7-parameter similarity transform `V' = s * R * V + t` to every vertex.
    public func applying(_ transform: Transform7P) -> TerrainMesh {
        let transformed = vertices.map { transform.apply(to: $0) }
        return TerrainMesh(vertices: transformed, triangles: triangles)
    }

    /// Applies a uniform relative scale factor `s` about the mesh centroid.
    public func scaled(by factor: Double) -> TerrainMesh {
        guard !vertices.isEmpty, factor > 0 else { return self }
        var cx = 0.0, cy = 0.0, cz = 0.0
        for v in vertices {
            cx += v[0]; cy += v[1]; cz += v[2]
        }
        let inv = 1.0 / Double(vertices.count)
        cx *= inv; cy *= inv; cz *= inv
        let scaledVerts = vertices.map { v in
            [
                cx + (v[0] - cx) * factor,
                cy + (v[1] - cy) * factor,
                cz + (v[2] - cz) * factor
            ]
        }
        return TerrainMesh(vertices: scaledVerts, triangles: triangles)
    }
}

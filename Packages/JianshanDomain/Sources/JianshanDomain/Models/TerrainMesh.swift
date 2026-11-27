import Foundation

/// Single-source-of-truth 3D terrain mesh shared across capture, reconstruction, storage, and rendering.
/// Carries optional per-vertex RGB colors (0...255) and optional regular heightfield grid dimensions
/// so RealityKit can generate crisp photographic `TextureResource` surfaces natively on iOS 17+.
public struct TerrainMesh: Sendable, Equatable {
    /// 3D vertices `[x, y, z]` (local meters or projected `(E, N, H_ortho)`).
    public var vertices: [[Double]]
    /// Zero-based triangle vertex indices `(i0, i1, i2)`.
    public var triangles: [(Int, Int, Int)]
    /// Optional per-vertex RGB colors `[r, g, b]` in `0...255`, aligned 1:1 with `vertices`.
    public var vertexColors: [[UInt8]]
    /// Optional regular grid dimensions `(cols, rows)` when generated as a structured heightfield.
    public var gridWidth: Int?
    public var gridHeight: Int?

    public init(
        vertices: [[Double]],
        triangles: [(Int, Int, Int)] = [],
        vertexColors: [[UInt8]] = [],
        gridWidth: Int? = nil,
        gridHeight: Int? = nil
    ) {
        self.vertices = vertices
        self.triangles = triangles
        self.vertexColors = vertexColors
        self.gridWidth = gridWidth
        self.gridHeight = gridHeight
    }

    public static func == (lhs: TerrainMesh, rhs: TerrainMesh) -> Bool {
        guard lhs.vertices == rhs.vertices,
              lhs.vertexColors == rhs.vertexColors,
              lhs.gridWidth == rhs.gridWidth,
              lhs.gridHeight == rhs.gridHeight,
              lhs.triangles.count == rhs.triangles.count else {
            return false
        }
        for i in 0..<lhs.triangles.count {
            if lhs.triangles[i] != rhs.triangles[i] { return false }
        }
        return true
    }

    public var hasRGBColors: Bool {
        !vertexColors.isEmpty && vertexColors.count == vertices.count
    }

    /// Returns `(min, max)` over all vertices along `axis` (1 for Y-up RealityKit, 2 for Z-up geodetic).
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
        return TerrainMesh(
            vertices: transformed,
            triangles: triangles,
            vertexColors: vertexColors,
            gridWidth: gridWidth,
            gridHeight: gridHeight
        )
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
        return TerrainMesh(
            vertices: scaledVerts,
            triangles: triangles,
            vertexColors: vertexColors,
            gridWidth: gridWidth,
            gridHeight: gridHeight
        )
    }
}

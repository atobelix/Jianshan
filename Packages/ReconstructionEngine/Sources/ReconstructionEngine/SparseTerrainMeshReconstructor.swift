import Foundation
import simd
import JianshanDomain
import ProjectStorage

/// Deterministic 2.5D terrain surface reconstructor from real captured sparse point clouds (`preview_cloud.ply`)
/// and IMU gravity vectors (`poses.jsonl`).
/// Performs IMU gravity auto-leveling, regular grid elevation interpolation (IDW), and triangle mesh generation.
public struct SparseTerrainMeshReconstructor: Sendable {
    private let meshIO = TerrainMeshIO()

    public init() {}

    /// Computes a 3x3 rotation matrix that aligns the mean captured IMU gravity vector to `(0, -1, 0)`.
    public func gravityAlignmentRotation(meanGravity: SIMD3<Float>) -> simd_float3x3 {
        let gLen = simd_length(meanGravity)
        guard gLen > 1e-4 else { return matrix_identity_float3x3 }
        let g = meanGravity / gLen
        let target = SIMD3<Float>(0, -1, 0)
        let dotVal = simd_clamp(simd_dot(g, target), -1.0, 1.0)
        if dotVal > 0.9999 { return matrix_identity_float3x3 }
        if dotVal < -0.9999 {
            return simd_float3x3(simd_quatf(angle: .pi, axis: SIMD3<Float>(1, 0, 0)))
        }
        let axis = simd_normalize(simd_cross(g, target))
        let angle = acos(dotVal)
        return simd_float3x3(simd_quatf(angle: angle, axis: axis))
    }

    /// Reconstructs a real triangulated heightfield mesh from captured 3D points and saves both `.ply` and `.obj`.
    public func buildTerrainMesh(
        from points: [[Double]],
        meanGravity: SIMD3<Float>,
        quality: ReconstructionQuality
    ) throws -> TerrainMesh {
        guard points.count >= 9 else {
            throw ReconstructionError.insufficientFrames(minimumRequired: 12)
        }

        let rot = gravityAlignmentRotation(meanGravity: meanGravity)
        let leveled: [SIMD3<Double>] = points.map { p in
            let v = rot * SIMD3<Float>(Float(p[0]), Float(p[1]), Float(p[2]))
            return SIMD3<Double>(Double(v.x), Double(v.y), Double(v.z))
        }

        var minX = Double.infinity, maxX = -Double.infinity
        var minZ = Double.infinity, maxZ = -Double.infinity
        for p in leveled {
            minX = min(minX, p.x); maxX = max(maxX, p.x)
            minZ = min(minZ, p.z); maxZ = max(maxZ, p.z)
        }
        let spanX = max(maxX - minX, 0.1)
        let spanZ = max(maxZ - minZ, 0.1)

        let gridRes: Int
        switch quality {
        case .preview: gridRes = 24
        case .standard: gridRes = 40
        case .high: gridRes = 64
        }

        let stepX = spanX / Double(gridRes - 1)
        let stepZ = spanZ / Double(gridRes - 1)
        let searchRadius2 = pow(max(stepX, stepZ) * 2.4, 2)

        var vertices: [[Double]] = []
        vertices.reserveCapacity(gridRes * gridRes)
        var validMask = [Bool](repeating: false, count: gridRes * gridRes)

        for r in 0..<gridRes {
            let gz = minZ + Double(r) * stepZ
            for c in 0..<gridRes {
                let gx = minX + Double(c) * stepX
                var weightSum = 0.0
                var elevSum = 0.0
                for p in leveled {
                    let dx = p.x - gx
                    let dz = p.z - gz
                    let d2 = dx * dx + dz * dz
                    if d2 <= searchRadius2 {
                        let w = 1.0 / (d2 + 1e-6)
                        weightSum += w
                        elevSum += w * p.y
                    }
                }
                if weightSum > 0 {
                    vertices.append([gx, elevSum / weightSum, gz])
                    validMask[r * gridRes + c] = true
                } else {
                    vertices.append([gx, 0.0, gz])
                }
            }
        }

        var triangles: [(Int, Int, Int)] = []
        for r in 0..<(gridRes - 1) {
            for c in 0..<(gridRes - 1) {
                let i0 = r * gridRes + c
                let i1 = i0 + 1
                let i2 = i0 + gridRes
                let i3 = i2 + 1
                if validMask[i0] && validMask[i1] && validMask[i2] {
                    triangles.append((i0, i2, i1))
                }
                if validMask[i1] && validMask[i2] && validMask[i3] {
                    triangles.append((i1, i2, i3))
                }
            }
        }

        guard !triangles.isEmpty else {
            throw ReconstructionError.sessionFailed("稀疏点云分布过散，无法构建有效地形网格。")
        }
        return TerrainMesh(vertices: vertices, triangles: triangles)
    }

    public func writeMesh(_ mesh: TerrainMesh, plyURL: URL, objURL: URL) throws {
        try meshIO.writePLY(mesh, to: plyURL)
        try meshIO.writeOBJ(mesh, to: objURL)
    }
}

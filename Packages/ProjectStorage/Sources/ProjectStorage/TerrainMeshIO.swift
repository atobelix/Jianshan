import Foundation
import JianshanDomain

/// Real ASCII PLY & Wavefront OBJ mesh reader/writer with RGB vertex color support
/// and exact triangle-plane contour extraction.
public struct TerrainMeshIO: Sendable {
    public init() {}

    public func readPLY(from url: URL) throws -> TerrainMesh {
        let content = try String(contentsOf: url, encoding: .utf8)
        let lines = content.components(separatedBy: .newlines)
        var vertexCount = 0
        var faceCount = 0
        var hasRGB = false
        var gridW: Int?
        var gridH: Int?
        var headerEndIdx = 0

        for (idx, raw) in lines.enumerated() {
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("element vertex ") {
                vertexCount = Int(line.dropFirst("element vertex ".count)) ?? 0
            } else if line.hasPrefix("element face ") {
                faceCount = Int(line.dropFirst("element face ".count)) ?? 0
            } else if line == "property uchar red" {
                hasRGB = true
            } else if line.hasPrefix("comment grid ") {
                let dims = line.dropFirst("comment grid ".count).split(separator: " ")
                if dims.count == 2 {
                    gridW = Int(dims[0])
                    gridH = Int(dims[1])
                }
            } else if line == "end_header" {
                headerEndIdx = idx + 1
                break
            }
        }

        var vertices: [[Double]] = []
        var colors: [[UInt8]] = []
        vertices.reserveCapacity(vertexCount)
        if hasRGB { colors.reserveCapacity(vertexCount) }

        var cursor = headerEndIdx
        while cursor < lines.count && vertices.count < vertexCount {
            let parts = lines[cursor].split(whereSeparator: \.isWhitespace)
            cursor += 1
            if parts.count >= 3,
               let x = Double(parts[0]),
               let y = Double(parts[1]),
               let z = Double(parts[2]) {
                vertices.append([x, y, z])
                if hasRGB && parts.count >= 6,
                   let r = UInt8(parts[3]),
                   let g = UInt8(parts[4]),
                   let b = UInt8(parts[5]) {
                    colors.append([r, g, b])
                }
            }
        }

        var triangles: [(Int, Int, Int)] = []
        triangles.reserveCapacity(faceCount)
        while cursor < lines.count && triangles.count < faceCount {
            let parts = lines[cursor].split(whereSeparator: \.isWhitespace)
            cursor += 1
            if parts.count >= 4,
               let n = Int(parts[0]), n >= 3,
               let i0 = Int(parts[1]),
               let i1 = Int(parts[2]),
               let i2 = Int(parts[3]) {
                triangles.append((i0, i1, i2))
                if n == 4, parts.count >= 5, let i3 = Int(parts[4]) {
                    triangles.append((i0, i2, i3))
                }
            }
        }

        return TerrainMesh(
            vertices: vertices,
            triangles: triangles,
            vertexColors: colors.count == vertices.count ? colors : [],
            gridWidth: gridW,
            gridHeight: gridH
        )
    }

    public func writePLY(_ mesh: TerrainMesh, to url: URL) throws {
        let includeRGB = mesh.hasRGBColors
        var lines: [String] = [
            "ply",
            "format ascii 1.0"
        ]
        if let gw = mesh.gridWidth, let gh = mesh.gridHeight {
            lines.append("comment grid \(gw) \(gh)")
        }
        lines.append(contentsOf: [
            "element vertex \(mesh.vertices.count)",
            "property double x",
            "property double y",
            "property double z"
        ])
        if includeRGB {
            lines.append(contentsOf: [
                "property uchar red",
                "property uchar green",
                "property uchar blue"
            ])
        }
        if !mesh.triangles.isEmpty {
            lines.append("element face \(mesh.triangles.count)")
            lines.append("property list uchar int vertex_indices")
        }
        lines.append("end_header")

        for (idx, v) in mesh.vertices.enumerated() {
            if includeRGB {
                let c = mesh.vertexColors[idx]
                lines.append(String(format: "%.6f %.6f %.6f %u %u %u", v[0], v[1], v[2], c[0], c[1], c[2]))
            } else {
                lines.append(String(format: "%.6f %.6f %.6f", v[0], v[1], v[2]))
            }
        }
        for (a, b, c) in mesh.triangles {
            lines.append("3 \(a) \(b) \(c)")
        }

        try (lines.joined(separator: "\n") + "\n").write(to: url, atomically: true, encoding: .utf8)
    }

    public func readOBJ(from url: URL) throws -> TerrainMesh {
        let content = try String(contentsOf: url, encoding: .utf8)
        var vertices: [[Double]] = []
        var colors: [[UInt8]] = []
        var triangles: [(Int, Int, Int)] = []
        var gridW: Int?
        var gridH: Int?

        for raw in content.components(separatedBy: .newlines) {
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("# grid ") {
                let dims = line.dropFirst("# grid ".count).split(separator: " ")
                if dims.count == 2 {
                    gridW = Int(dims[0])
                    gridH = Int(dims[1])
                }
            } else if line.hasPrefix("v ") {
                let parts = line.split(whereSeparator: \.isWhitespace)
                if parts.count >= 4,
                   let x = Double(parts[1]),
                   let y = Double(parts[2]),
                   let z = Double(parts[3]) {
                    vertices.append([x, y, z])
                    if parts.count >= 7,
                       let r = Double(parts[4]),
                       let g = Double(parts[5]),
                       let b = Double(parts[6]) {
                        colors.append([
                            UInt8(clamping: Int((r * 255.0).rounded())),
                            UInt8(clamping: Int((g * 255.0).rounded())),
                            UInt8(clamping: Int((b * 255.0).rounded()))
                        ])
                    }
                }
            } else if line.hasPrefix("f ") {
                let parts = line.split(whereSeparator: \.isWhitespace).dropFirst()
                let indices: [Int] = parts.compactMap { token in
                    guard let rawIdx = Int(token.split(separator: "/").first ?? "") else { return nil }
                    return rawIdx > 0 ? rawIdx - 1 : vertices.count + rawIdx
                }
                if indices.count >= 3 {
                    for k in 1..<(indices.count - 1) {
                        triangles.append((indices[0], indices[k], indices[k + 1]))
                    }
                }
            }
        }
        return TerrainMesh(
            vertices: vertices,
            triangles: triangles,
            vertexColors: colors.count == vertices.count ? colors : [],
            gridWidth: gridW,
            gridHeight: gridH
        )
    }

    public func writeOBJ(
        _ mesh: TerrainMesh,
        to url: URL,
        perTriangleUVs: [Float]? = nil,
        textureFilename: String? = nil
    ) throws {
        var lines: [String] = ["# Jianshan Calibrated Spatial Mesh"]
        if let gw = mesh.gridWidth, let gh = mesh.gridHeight {
            lines.append("# grid \(gw) \(gh)")
        }
        let hasUV = (perTriangleUVs != nil && perTriangleUVs!.count == mesh.triangles.count * 6 && textureFilename != nil)
        if hasUV, let texName = textureFilename {
            let mtlURL = url.deletingPathExtension().appendingPathExtension("mtl")
            let mtlContent = """
            newmtl spatial_photo
            Ka 1.000 1.000 1.000
            Kd 1.000 1.000 1.000
            Ks 0.000 0.000 0.000
            d 1.0
            illum 1
            map_Kd \(texName)
            """
            try (mtlContent + "\n").write(to: mtlURL, atomically: true, encoding: .utf8)
            lines.append("mtllib \(mtlURL.lastPathComponent)")
            lines.append("usemtl spatial_photo")
        }

        lines.reserveCapacity(mesh.vertices.count + mesh.triangles.count * (hasUV ? 4 : 1) + 8)
        let includeRGB = mesh.hasRGBColors
        for (idx, v) in mesh.vertices.enumerated() {
            if includeRGB && !hasUV {
                let c = mesh.vertexColors[idx]
                lines.append(String(
                    format: "v %.6f %.6f %.6f %.4f %.4f %.4f",
                    v[0], v[1], v[2],
                    Double(c[0]) / 255.0, Double(c[1]) / 255.0, Double(c[2]) / 255.0
                ))
            } else {
                lines.append(String(format: "v %.6f %.6f %.6f", v[0], v[1], v[2]))
            }
        }
        if hasUV, let uvs = perTriangleUVs {
            for ti in 0..<mesh.triangles.count {
                let b = ti * 6
                lines.append(String(format: "vt %.6f %.6f", uvs[b], uvs[b + 1]))
                lines.append(String(format: "vt %.6f %.6f", uvs[b + 2], uvs[b + 3]))
                lines.append(String(format: "vt %.6f %.6f", uvs[b + 4], uvs[b + 5]))
            }
            for (ti, (a, b, c)) in mesh.triangles.enumerated() {
                let t0 = ti * 3 + 1
                lines.append("f \(a + 1)/\(t0) \(b + 1)/\(t0 + 1) \(c + 1)/\(t0 + 2)")
            }
        } else {
            for (a, b, c) in mesh.triangles {
                lines.append("f \(a + 1) \(b + 1) \(c + 1)")
            }
        }
        try (lines.joined(separator: "\n") + "\n").write(to: url, atomically: true, encoding: .utf8)
    }

    /// Extracts real contour polylines directly from a triangulated mesh via triangle-plane slicing.
    public func extractContours(
        from mesh: TerrainMesh,
        interval: Double,
        elevationAxis: Int = 2
    ) -> [(elevation: Double, vertices: [(Double, Double)])] {
        guard interval > 1e-4, !mesh.triangles.isEmpty,
              let range = mesh.elevationRange(axis: elevationAxis) else {
            return []
        }

        let xAxis = 0
        let yAxis = elevationAxis == 2 ? 1 : 2

        let startLevel = ceil(range.min / interval) * interval
        let endLevel = floor(range.max / interval) * interval
        guard startLevel <= endLevel else { return [] }

        var results: [(elevation: Double, vertices: [(Double, Double)])] = []
        var level = startLevel

        while level <= endLevel + 1e-9 {
            var segments: [((Double, Double), (Double, Double))] = []

            for (i0, i1, i2) in mesh.triangles {
                guard i0 < mesh.vertices.count, i1 < mesh.vertices.count, i2 < mesh.vertices.count else { continue }
                let verts = [mesh.vertices[i0], mesh.vertices[i1], mesh.vertices[i2]]
                let edges = [(0, 1), (1, 2), (2, 0)]
                var crossings: [(Double, Double)] = []

                for (a, b) in edges {
                    let za = verts[a][elevationAxis]
                    let zb = verts[b][elevationAxis]
                    if (za <= level && zb > level) || (zb <= level && za > level) {
                        let t = (level - za) / (zb - za)
                        let px = verts[a][xAxis] + t * (verts[b][xAxis] - verts[a][xAxis])
                        let py = verts[a][yAxis] + t * (verts[b][yAxis] - verts[a][yAxis])
                        crossings.append((px, py))
                    }
                }
                if crossings.count == 2 {
                    segments.append((crossings[0], crossings[1]))
                }
            }

            for chain in chainSegments(segments, tolerance: 1e-4) {
                results.append((elevation: level, vertices: chain))
            }
            level += interval
        }
        return results
    }

    private func chainSegments(
        _ rawSegments: [((Double, Double), (Double, Double))],
        tolerance: Double
    ) -> [[(Double, Double)]] {
        var remaining = rawSegments
        var chains: [[(Double, Double)]] = []
        let tol2 = tolerance * tolerance

        func close(_ a: (Double, Double), _ b: (Double, Double)) -> Bool {
            let dx = a.0 - b.0, dy = a.1 - b.1
            return dx * dx + dy * dy <= tol2
        }

        while !remaining.isEmpty {
            let first = remaining.removeFirst()
            var chain = [first.0, first.1]
            var extended = true
            while extended {
                extended = false
                for idx in remaining.indices {
                    let seg = remaining[idx]
                    if close(chain.last!, seg.0) {
                        chain.append(seg.1)
                        remaining.remove(at: idx)
                        extended = true
                        break
                    } else if close(chain.last!, seg.1) {
                        chain.append(seg.0)
                        remaining.remove(at: idx)
                        extended = true
                        break
                    } else if close(chain.first!, seg.1) {
                        chain.insert(seg.0, at: 0)
                        remaining.remove(at: idx)
                        extended = true
                        break
                    } else if close(chain.first!, seg.0) {
                        chain.insert(seg.1, at: 0)
                        remaining.remove(at: idx)
                        extended = true
                        break
                    }
                }
            }
            chains.append(chain)
        }
        return chains
    }
}

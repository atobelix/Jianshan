import Foundation
import simd
import SplatIO
import JianshanDomain
import SpatialFusionCore

/// Zero-MLX Pure-Metal oriented surface-disc 3D Gaussian Splat (.spz) & 24-bit RGB vertex recoloring builder.
/// Runs cleanly on ALL iPhones (including A12 / Apple5 iPhone XS Max) by fusing multi-view consistent
/// MVS depth maps + depth-gradient surface normals + full 24-bit sRGB colors into voxel-deduplicated
/// flat surface discs aligned 1:1 with the companion TSDF measurable mesh.
public enum PureMetalSurfaceSplatBuilder {

    public struct VerifiedDepthView: Sendable {
        public let width: Int
        public let height: Int
        public let fx: Float
        public let fy: Float
        public let cx: Float
        public let cy: Float
        public let cameraToWorld: simd_float4x4
        public let depths: [Float]
        public let confidence: [Float]
        public let rgba: [UInt8]

        public init(
            width: Int, height: Int,
            fx: Float, fy: Float, cx: Float, cy: Float,
            cameraToWorld: simd_float4x4,
            depths: [Float], confidence: [Float], rgba: [UInt8]
        ) {
            self.width = width
            self.height = height
            self.fx = fx; self.fy = fy; self.cx = cx; self.cy = cy
            self.cameraToWorld = cameraToWorld
            self.depths = depths
            self.confidence = confidence
            self.rgba = rgba
        }
    }

    private struct VoxelKey: Hashable {
        let x: Int32
        let y: Int32
        let z: Int32
    }

    private struct SplatAccum {
        var posSum: SIMD3<Float> = .zero
        var normalSum: SIMD3<Float> = .zero
        var colorSum: SIMD3<Float> = .zero
        var scaleSum: Float = 0
        var weightSum: Float = 0
        var count: Int = 0
    }

    /// Fuses multi-view consistent depth maps into oriented flat 3D Gaussian discs and exports `.spz`
    /// in standard 3DGS RDF axes (turned 180° about Z from ARKit Y-up, matching `GaussianViewportController`).
    @discardableResult
    public static func buildAndWriteSPZ(
        views: [VerifiedDepthView],
        voxelSizeMeters: Float = 0.005,
        maxSplats: Int = 180_000,
        to spzURL: URL
    ) async throws -> Int {
        let points = buildSplatPoints(views: views, voxelSizeMeters: voxelSizeMeters, maxSplats: maxSplats)
        guard !points.isEmpty else { return 0 }
        try FileManager.default.createDirectory(at: spzURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        let writer = try SPZSceneWriter(toFileAtPath: spzURL.path)
        try await writer.start(numPoints: points.count)
        try await writer.write(points)
        try await writer.close()
        return points.count
    }

    /// Pure-Swift/SIMD oriented surface-disc builder (public for unit tests).
    public static func buildSplatPoints(
        views: [VerifiedDepthView],
        voxelSizeMeters: Float = 0.005,
        maxSplats: Int = 180_000
    ) -> [SplatPoint] {
        let invVoxel = 1.0 / max(voxelSizeMeters, 0.002)
        var grid: [VoxelKey: SplatAccum] = [:]
        grid.reserveCapacity(min(maxSplats, 120_000))

        for view in views {
            let w = view.width, h = view.height
            guard w > 4, h > 4,
                  view.depths.count == w * h,
                  view.confidence.count == w * h,
                  view.rgba.count >= w * h * 4 else { continue }

            let invFx = 1.0 / max(view.fx, 1.0)
            let invFy = 1.0 / max(view.fy, 1.0)
            let c2w = view.cameraToWorld
            let rot3 = simd_float3x3(
                SIMD3<Float>(c2w.columns.0.x, c2w.columns.0.y, c2w.columns.0.z),
                SIMD3<Float>(c2w.columns.1.x, c2w.columns.1.y, c2w.columns.1.z),
                SIMD3<Float>(c2w.columns.2.x, c2w.columns.2.y, c2w.columns.2.z)
            )
            let camPos = SIMD3<Float>(c2w.columns.3.x, c2w.columns.3.y, c2w.columns.3.z)

            for y in 1..<(h - 1) {
                let row = y * w
                for x in 1..<(w - 1) {
                    let idx = row + x
                    let z = view.depths[idx]
                    guard z > 0.15 && z < 8.0 && z.isFinite else { continue }
                    let conf = view.confidence[idx]
                    guard conf >= 0.20 else { continue }

                    let xCam = (Float(x) - view.cx) * z * invFx
                    let yCam = -(Float(y) - view.cy) * z * invFy
                    let pWorld4 = c2w * SIMD4<Float>(xCam, yCam, -z, 1.0)
                    let pWorld = SIMD3<Float>(pWorld4.x, pWorld4.y, pWorld4.z)

                    // Local surface normal from valid neighbors (oriented toward camera)
                    let zL = view.depths[idx - 1], zR = view.depths[idx + 1]
                    let zU = view.depths[idx - w], zD = view.depths[idx + w]
                    var worldNormal = simd_normalize(camPos - pWorld)
                    if zL > 0.15 && zR > 0.15 && zU > 0.15 && zD > 0.15 &&
                       abs(zR - zL) < 0.08 * z && abs(zD - zU) < 0.08 * z {
                        let pL = SIMD3<Float>((Float(x - 1) - view.cx) * zL * invFx, -(Float(y) - view.cy) * zL * invFy, -zL)
                        let pR = SIMD3<Float>((Float(x + 1) - view.cx) * zR * invFx, -(Float(y) - view.cy) * zR * invFy, -zR)
                        let pU = SIMD3<Float>((Float(x) - view.cx) * zU * invFx, -(Float(y - 1) - view.cy) * zU * invFy, -zU)
                        let pD = SIMD3<Float>((Float(x) - view.cx) * zD * invFx, -(Float(y + 1) - view.cy) * zD * invFy, -zD)
                        let rawN = simd_cross(pR - pL, pU - pD)
                        let len = simd_length(rawN)
                        if len > 1e-6 {
                            var wn = simd_normalize(rot3 * (rawN / len))
                            if simd_dot(wn, camPos - pWorld) < 0 { wn = -wn }
                            worldNormal = wn
                        }
                    }

                    let key = VoxelKey(
                        x: Int32(floor(pWorld.x * invVoxel)),
                        y: Int32(floor(pWorld.y * invVoxel)),
                        z: Int32(floor(pWorld.z * invVoxel))
                    )
                    let footprint = max(voxelSizeMeters * 0.72, min(0.032, z * invFx * 1.25))
                    let rOff = idx * 4
                    let rgb = SIMD3<Float>(
                        Float(view.rgba[rOff + 0]),
                        Float(view.rgba[rOff + 1]),
                        Float(view.rgba[rOff + 2])
                    )

                    var entry = grid[key] ?? SplatAccum()
                    entry.posSum += pWorld * conf
                    entry.normalSum += worldNormal * conf
                    entry.colorSum += rgb * conf
                    entry.scaleSum += footprint * conf
                    entry.weightSum += conf
                    entry.count += 1
                    grid[key] = entry
                }
            }
        }

        guard !grid.isEmpty else { return [] }

        // Sort strongest / most-observed surfels first if over budget
        let entries: [SplatAccum]
        if grid.count > maxSplats {
            entries = Array(grid.values.sorted { $0.weightSum > $1.weightSum }.prefix(maxSplats))
        } else {
            entries = Array(grid.values)
        }

        let halfTurnZ = simd_quatf(ix: 0, iy: 0, iz: 1, r: 0)
        var splats: [SplatPoint] = []
        splats.reserveCapacity(entries.count)

        for acc in entries where acc.weightSum > 1e-5 {
            let invW = 1.0 / acc.weightSum
            let pYUp = acc.posSum * invW
            let nRaw = acc.normalSum
            let nLen = simd_length(nRaw)
            let nYUp = nLen > 1e-5 ? (nRaw / nLen) : SIMD3<Float>(0, 1, 0)
            let rgbF = acc.colorSum * invW
            let rgb8 = SIMD3<UInt8>(
                UInt8(clamping: Int(rgbF.x.rounded())),
                UInt8(clamping: Int(rgbF.y.rounded())),
                UInt8(clamping: Int(rgbF.z.rounded()))
            )
            let st = max(0.0025, min(0.035, acc.scaleSum * invW))
            let sn = max(0.0008, st * 0.22)

            // Orient disc local +Z onto world surface normal, then apply 180° Z-turn to standard 3DGS RDF axes
            let rotYUp = rotationFromPlusZ(to: nYUp)
            let posRDF = SIMD3<Float>(-pYUp.x, -pYUp.y, pYUp.z)
            let rotRDF = simd_normalize(halfTurnZ * rotYUp)
            let opacity = min(0.96, 0.72 + 0.06 * Float(min(acc.count, 4)))

            splats.append(SplatPoint(
                position: posRDF,
                color: .sRGBUInt8(rgb8),
                opacity: .linearFloat(opacity),
                scale: .linearFloat(SIMD3<Float>(st, st, sn)),
                rotation: rotRDF
            ))
        }
        return splats
    }

    /// Projects each vertex of `mesh` onto the best fronto-parallel verified view to upgrade
    /// 16-bit RGB565 voxel colors into crisp 24-bit full-RGB photographic vertex colors.
    public static func recolorMesh(_ mesh: TerrainMesh, using views: [VerifiedDepthView]) -> TerrainMesh {
        guard !mesh.vertices.isEmpty, !views.isEmpty else { return mesh }
        let existingColors = mesh.hasRGBColors ? mesh.vertexColors : [[UInt8]](repeating: [160, 164, 160], count: mesh.vertices.count)
        let w2cs = views.map { $0.cameraToWorld.inverse }
        var outColors = existingColors

        for vi in mesh.vertices.indices {
            let v = mesh.vertices[vi]
            guard v.count == 3 else { continue }
            let wp = SIMD4<Float>(Float(v[0]), Float(v[1]), Float(v[2]), 1.0)
            var bestScore: Float = -1
            var bestRGB: [UInt8]?

            for (ci, view) in views.enumerated() {
                let cam = w2cs[ci] * wp
                let z = -cam.z
                guard z > 0.18 && z < 6.0 else { continue }
                let u = Int((cam.x * view.fx / z + view.cx).rounded())
                let py = Int((-cam.y * view.fy / z + view.cy).rounded())
                guard u >= 1 && u < view.width - 1 && py >= 1 && py < view.height - 1 else { continue }
                let pix = py * view.width + u
                let measZ = view.depths[pix]
                guard measZ > 0.15 && abs(measZ - z) <= max(0.035, 0.06 * z) else { continue }
                let conf = view.confidence[pix]
                let centerPenalty = 1.0 - 0.5 * (abs(Float(u) - view.cx) / max(view.cx, 1) + abs(Float(py) - view.cy) / max(view.cy, 1))
                let score = conf * max(0.2, centerPenalty) / max(z, 0.3)
                if score > bestScore {
                    bestScore = score
                    let off = pix * 4
                    bestRGB = [view.rgba[off], view.rgba[off + 1], view.rgba[off + 2]]
                }
            }
            if let rgb = bestRGB {
                outColors[vi] = rgb
            }
        }
        return TerrainMesh(
            vertices: mesh.vertices,
            triangles: mesh.triangles,
            vertexColors: outColors,
            gridWidth: mesh.gridWidth,
            gridHeight: mesh.gridHeight
        )
    }

    private static func rotationFromPlusZ(to normal: SIMD3<Float>) -> simd_quatf {
        let n = simd_normalize(normal)
        if n.z > 0.9999 {
            return simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        }
        if n.z < -0.9999 {
            return simd_quatf(angle: .pi, axis: SIMD3<Float>(1, 0, 0))
        }
        let axis = simd_normalize(SIMD3<Float>(-n.y, n.x, 0))
        let angle = acos(simd_clamp(n.z, -1.0, 1.0))
        return simd_quatf(angle: angle, axis: axis)
    }
}

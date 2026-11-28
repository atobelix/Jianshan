import Foundation
import simd
import JianshanDomain

/// Fast half-resolution mesh Z-buffer visibility pass for per-texel occlusion testing (RFC v2.0 §5.4.2, Review R5 & #7).
public struct ViewDepthBuffer: Sendable {
    public let width: Int
    public let height: Int
    /// Camera-space positive depth `z` in meters (`Float.greatestFiniteMagnitude` = background).
    public let depth: [Float]
    public let worldToCam: simd_float4x4
    public let fx: Float
    public let fy: Float
    public let cx: Float
    public let cy: Float

    /// Per-texel adaptive occlusion test: returns true if `worldPoint` is visible (not occluded by foreground geometry).
    @inline(__always)
    public func isVisible(
        worldPoint: SIMD3<Float>,
        cosIncidence: Float,
        relaxationMultiplier: Float = 1.0
    ) -> Bool {
        let camH = worldToCam * SIMD4<Float>(worldPoint.x, worldPoint.y, worldPoint.z, 1.0)
        let z = -camH.z
        guard z > 0.15 && z < 12.0 else { return false }
        let u = Int((camH.x * fx / z + cx).rounded())
        let v = Int((-camH.y * fy / z + cy).rounded())
        guard u >= 1 && u < width - 1 && v >= 1 && v < height - 1 else { return false }
        let zBuf = depth[v * width + u]
        guard zBuf < 1e6 else { return true }
        let eps = max(0.012, (0.018 * z) / max(cosIncidence, 0.25)) * relaxationMultiplier
        return z <= zBuf + eps
    }
}

public enum ZBufferVisibilityPass {
    /// Rasterizes `mesh` into a compact half-resolution depth buffer for one camera view.
    public static func renderDepthBuffer(
        mesh: TerrainMesh,
        worldToCam: simd_float4x4,
        intrinsics: simd_float3x3,
        sensorWidth: Float,
        sensorHeight: Float,
        targetWidth: Int = 640
    ) -> ViewDepthBuffer {
        let scale = Float(targetWidth) / max(sensorWidth, 1.0)
        let w = max(32, targetWidth)
        let h = max(32, Int((sensorHeight * scale).rounded()))
        let fx = intrinsics.columns.0.x * scale
        let fy = intrinsics.columns.1.y * scale
        let cx = intrinsics.columns.2.x * scale
        let cy = intrinsics.columns.2.y * scale

        var zBuf = [Float](repeating: Float.greatestFiniteMagnitude, count: w * h)

        // Transform all vertices once
        var proj = [(u: Float, v: Float, z: Float, valid: Bool)](repeating: (0, 0, 0, false), count: mesh.vertices.count)
        for i in mesh.vertices.indices {
            let mv = mesh.vertices[i]
            guard mv.count >= 3 else { continue }
            let camH = worldToCam * SIMD4<Float>(Float(mv[0]), Float(mv[1]), Float(mv[2]), 1.0)
            let z = -camH.z
            guard z > 0.15 && z < 15.0 else { continue }
            let u = camH.x * fx / z + cx
            let v = -camH.y * fy / z + cy
            proj[i] = (u, v, z, true)
        }

        for t in mesh.triangles {
            guard t.0 < proj.count, t.1 < proj.count, t.2 < proj.count else { continue }
            let p0 = proj[t.0], p1 = proj[t.1], p2 = proj[t.2]
            guard p0.valid && p1.valid && p2.valid else { continue }

            let minX = max(0, Int(floor(min(p0.u, min(p1.u, p2.u)))))
            let maxX = min(w - 1, Int(ceil(max(p0.u, max(p1.u, p2.u)))))
            let minY = max(0, Int(floor(min(p0.v, min(p1.v, p2.v)))))
            let maxY = min(h - 1, Int(ceil(max(p0.v, max(p1.v, p2.v)))))
            guard minX <= maxX && minY <= maxY else { continue }

            let denom = (p1.v - p2.v) * (p0.u - p2.u) + (p2.u - p1.u) * (p0.v - p2.v)
            guard abs(denom) > 1e-4 else { continue }
            let invD = 1.0 / denom
            let invZ0 = 1.0 / p0.z, invZ1 = 1.0 / p1.z, invZ2 = 1.0 / p2.z

            for py in minY...maxY {
                let fyP = Float(py) + 0.5
                for px in minX...maxX {
                    let fxP = Float(px) + 0.5
                    let w0 = ((p1.v - p2.v) * (fxP - p2.u) + (p2.u - p1.u) * (fyP - p2.v)) * invD
                    if w0 < -1e-3 { continue }
                    let w1 = ((p2.v - p0.v) * (fxP - p2.u) + (p0.u - p2.u) * (fyP - p2.v)) * invD
                    if w1 < -1e-3 { continue }
                    let w2 = 1.0 - w0 - w1
                    if w2 < -1e-3 { continue }
                    let invZ = w0 * invZ0 + w1 * invZ1 + w2 * invZ2
                    guard invZ > 1e-4 else { continue }
                    let z = 1.0 / invZ
                    let idx = py * w + px
                    if z < zBuf[idx] { zBuf[idx] = z }
                }
            }
        }

        return ViewDepthBuffer(width: w, height: h, depth: zBuf, worldToCam: worldToCam, fx: fx, fy: fy, cx: cx, cy: cy)
    }
}

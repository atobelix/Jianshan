import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import simd
import JianshanDomain

/// Multi-view high-resolution photo texture baker.
/// Packs every triangle of an arbitrary 3D Surface Nets mesh into a non-overlapping
/// UV texture atlas (`2048x2048` PNG) and projects real keyframe camera pixels onto
/// every texel using best-view selection + bilinear sampling + 1px seam-free gutter dilation.
public enum MultiViewTextureBaker {

    public struct BakedTextureResult: Sendable {
        public let textureURL: URL
        public let uvURL: URL
        public let atlasSize: Int
        public let texturedTriangleCount: Int
    }

    private struct CameraView {
        let index: Int
        let imageURL: URL
        let camPos: SIMD3<Float>
        let worldToCam: simd_float4x4
        let intrinsics: simd_float3x3
        let sharpness: Float
        let imgW: Float
        let imgH: Float
    }

    private struct DecodedImage {
        let width: Int
        let height: Int
        let rgba: [UInt8]
    }

    /// Bakes a high-resolution UV photo texture atlas from captured keyframes onto `mesh`.
    /// Saves `model_texture.png` and companion `model_uv.bin` (Float32 array of `triangles.count * 6`).
    public static func bake(
        mesh: TerrainMesh,
        keyframes: [KeyframeMeta],
        framesDirectory: URL,
        outputTextureURL: URL,
        outputUVURL: URL,
        atlasSize: Int = 2048
    ) -> BakedTextureResult? {
        let triCount = mesh.triangles.count
        guard triCount > 0, !keyframes.isEmpty else { return nil }

        // 1. Prepare valid camera views with image dimensions read lazily from ImageIO headers (zero pixel decode)
        var views: [CameraView] = []
        views.reserveCapacity(keyframes.count)
        for (idx, kf) in keyframes.enumerated() {
            guard kf.cameraTransform.count == 16, kf.intrinsics.count == 9 else { continue }
            let url = framesDirectory.appendingPathComponent(kf.imageFilename)
            guard let dims = readImageDimensions(url: url), dims.width > 16, dims.height > 16 else { continue }
            let c2w = make4x4(kf.cameraTransform)
            let camPos = SIMD3<Float>(c2w.columns.3.x, c2w.columns.3.y, c2w.columns.3.z)
            views.append(CameraView(
                index: idx,
                imageURL: url,
                camPos: camPos,
                worldToCam: c2w.inverse,
                intrinsics: make3x3(kf.intrinsics),
                sharpness: Float(max(10.0, min(kf.sharpnessScore, 200.0))),
                imgW: Float(dims.width),
                imgH: Float(dims.height)
            ))
        }
        guard !views.isEmpty else { return nil }

        // 2. Right-triangle grid packing: 2 triangles per grid cell, guaranteed non-overlapping
        let effectiveAtlas = triCount < 3000 ? min(atlasSize, 1024) : atlasSize
        let cellsNeeded = (triCount + 1) / 2
        let gridSide = max(1, Int(ceil(sqrt(Double(cellsNeeded)))))
        let cellPx = Float(effectiveAtlas) / Float(gridSide)
        let margin = min(1.0, cellPx * 0.10)

        var uvBuffer = [Float](repeating: 0, count: triCount * 6)
        var buckets: [[Int]] = Array(repeating: [], count: views.count)
        var fallbackTris: [Int] = []

        // 3. Score every triangle against all candidate views (top-3 candidates per triangle)
        var triCandidates: [[(viewIdx: Int, score: Float)]] = Array(repeating: [], count: triCount)
        var assignedView = [Int](repeating: -1, count: triCount)

        for ti in 0..<triCount {
            let t = mesh.triangles[ti]
            guard t.0 < mesh.vertices.count, t.1 < mesh.vertices.count, t.2 < mesh.vertices.count else { continue }
            let v0 = vec3(mesh.vertices[t.0])
            let v1 = vec3(mesh.vertices[t.1])
            let v2 = vec3(mesh.vertices[t.2])
            let center = (v0 + v1 + v2) / 3.0
            let rawN = simd_cross(v1 - v0, v2 - v0)
            let nLen = simd_length(rawN)
            let normal = nLen > 1e-6 ? (rawN / nLen) : SIMD3<Float>(0, 1, 0)

            let (p0, p1, p2) = atlasTrianglePixels(index: ti, gridSide: gridSide, cellPx: cellPx, margin: margin)
            let invS = 1.0 / Float(effectiveAtlas)
            let base = ti * 6
            uvBuffer[base + 0] = p0.x * invS
            uvBuffer[base + 1] = 1.0 - p0.y * invS
            uvBuffer[base + 2] = p1.x * invS
            uvBuffer[base + 3] = 1.0 - p1.y * invS
            uvBuffer[base + 4] = p2.x * invS
            uvBuffer[base + 5] = 1.0 - p2.y * invS

            var cands: [(viewIdx: Int, score: Float)] = []
            for vi in 0..<views.count {
                let view = views[vi]
                guard projectPoint(v0, view: view) != nil,
                      projectPoint(v1, view: view) != nil,
                      projectPoint(v2, view: view) != nil else { continue }
                let toCam = view.camPos - center
                let dist = max(0.25, simd_length(toCam))
                let cosAngle = abs(simd_dot(normal, toCam / dist))
                guard cosAngle > 0.15 else { continue }
                // Prefer front-facing, close, sharp views
                let score = (cosAngle * cosAngle * sqrt(view.sharpness)) / (0.4 + dist)
                cands.append((vi, score))
            }
            if !cands.isEmpty {
                cands.sort { $0.score > $1.score }
                if cands.count > 4 { cands = Array(cands.prefix(4)) }
                let maxS = max(cands[0].score, 1e-5)
                // Normalize scores to [0, 1] so MRF smoothness weight is scale-invariant
                triCandidates[ti] = cands.map { ($0.viewIdx, $0.score / maxS) }
                assignedView[ti] = cands[0].viewIdx
            }
        }

        // 3b. Potts MRF spatial view-coherence smoothing over edge-adjacent triangles:
        // Forces contiguous surfaces (monitor, keyboard, desk) to share ONE coherent camera view,
        // eliminating per-triangle jigsaw patchwork seams.
        struct EdgeKey: Hashable { let a: Int; let b: Int }
        var edgeToTris: [EdgeKey: [Int]] = [:]
        edgeToTris.reserveCapacity(triCount * 2)
        for ti in 0..<triCount {
            let t = mesh.triangles[ti]
            for (u, v) in [(t.0, t.1), (t.1, t.2), (t.2, t.0)] {
                let key = EdgeKey(a: min(u, v), b: max(u, v))
                edgeToTris[key, default: []].append(ti)
            }
        }
        var triNeighbors = [[Int]](repeating: [], count: triCount)
        for list in edgeToTris.values where list.count == 2 {
            triNeighbors[list[0]].append(list[1])
            triNeighbors[list[1]].append(list[0])
        }

        let smoothnessWeight: Float = 0.85
        var nextAssigned = assignedView
        for _ in 0..<6 {
            for ti in 0..<triCount {
                let cands = triCandidates[ti]
                guard cands.count > 1 else { continue }
                let nbs = triNeighbors[ti]
                guard !nbs.isEmpty else { continue }
                var bestV = assignedView[ti]
                var bestObj: Float = -1.0
                for cand in cands {
                    var agree: Float = 0
                    for nb in nbs where assignedView[nb] == cand.viewIdx {
                        agree += 1.0
                    }
                    let obj = cand.score + smoothnessWeight * (agree / Float(nbs.count))
                    if obj > bestObj {
                        bestObj = obj
                        bestV = cand.viewIdx
                    }
                }
                nextAssigned[ti] = bestV
            }
            assignedView = nextAssigned
        }

        for ti in 0..<triCount {
            let vIdx = assignedView[ti]
            if vIdx >= 0 {
                buckets[vIdx].append(ti)
            } else {
                fallbackTris.append(ti)
            }
        }

        // 4. Allocate 2048x2048 RGBA atlas and rasterize triangles grouped by keyframe (1 photo in RAM at a time)
        var atlas = [UInt8](repeating: 255, count: effectiveAtlas * effectiveAtlas * 4)
        var texturedCount = 0

        for vi in 0..<views.count {
            let assigned = buckets[vi]
            guard !assigned.isEmpty else { continue }
            let view = views[vi]

            autoreleasepool {
                guard let decoded = decodeRGBA(url: view.imageURL) else {
                    fallbackTris.append(contentsOf: assigned)
                    return
                }
                let scaleX = Float(decoded.width) / view.imgW
                let scaleY = Float(decoded.height) / view.imgH

                for ti in assigned {
                    let t = mesh.triangles[ti]
                    let v0 = vec3(mesh.vertices[t.0])
                    let v1 = vec3(mesh.vertices[t.1])
                    let v2 = vec3(mesh.vertices[t.2])
                    let (p0, p1, p2) = atlasTrianglePixels(index: ti, gridSide: gridSide, cellPx: cellPx, margin: margin)
                    rasterizePhotoTriangle(
                        p0: p0, p1: p1, p2: p2,
                        v0: v0, v1: v1, v2: v2,
                        view: view,
                        image: decoded,
                        scaleX: scaleX,
                        scaleY: scaleY,
                        atlas: &atlas,
                        atlasSize: effectiveAtlas
                    )
                    texturedCount += 1
                }
            }
        }

        // 5. Fill any unviewed fallback triangles with their fused vertex RGB
        let hasRGB = mesh.hasRGBColors
        for ti in fallbackTris {
            let t = mesh.triangles[ti]
            let (p0, p1, p2) = atlasTrianglePixels(index: ti, gridSide: gridSide, cellPx: cellPx, margin: margin)
            let rgb: (UInt8, UInt8, UInt8)
            if hasRGB, t.0 < mesh.vertexColors.count, t.1 < mesh.vertexColors.count, t.2 < mesh.vertexColors.count {
                let c0 = mesh.vertexColors[t.0], c1 = mesh.vertexColors[t.1], c2 = mesh.vertexColors[t.2]
                rgb = (
                    UInt8((Int(c0[0]) + Int(c1[0]) + Int(c2[0])) / 3),
                    UInt8((Int(c0[1]) + Int(c1[1]) + Int(c2[1])) / 3),
                    UInt8((Int(c0[2]) + Int(c1[2]) + Int(c2[2])) / 3)
                )
            } else {
                rgb = (150, 154, 150)
            }
            fillFlatTriangle(p0: p0, p1: p1, p2: p2, rgb: rgb, atlas: &atlas, atlasSize: effectiveAtlas)
        }

        // 6. Write PNG texture and compact binary UV sidecar
        guard writePNG(rgba: atlas, size: effectiveAtlas, to: outputTextureURL) else { return nil }
        let uvData = uvBuffer.withUnsafeBufferPointer { Data(buffer: $0) }
        do {
            try uvData.write(to: outputUVURL, options: .atomic)
        } catch {
            JianshanLog.reconstruction.error("Failed to write UV sidecar: \(error.localizedDescription, privacy: .public)")
            return nil
        }

        JianshanLog.reconstruction.info("Baked \(effectiveAtlas)x\(effectiveAtlas) photo texture for \(texturedCount)/\(triCount) triangles")
        return BakedTextureResult(
            textureURL: outputTextureURL,
            uvURL: outputUVURL,
            atlasSize: effectiveAtlas,
            texturedTriangleCount: texturedCount
        )
    }

    private static func atlasTrianglePixels(
        index: Int,
        gridSide: Int,
        cellPx: Float,
        margin: Float
    ) -> (SIMD2<Float>, SIMD2<Float>, SIMD2<Float>) {
        let cell = index / 2
        let gx = cell % gridSide
        let gy = cell / gridSide
        let x0 = Float(gx) * cellPx
        let y0 = Float(gy) * cellPx
        let inner = max(1.0, cellPx - 2.0 * margin)

        if index % 2 == 0 {
            return (
                SIMD2<Float>(x0 + margin, y0 + margin),
                SIMD2<Float>(x0 + margin + inner, y0 + margin),
                SIMD2<Float>(x0 + margin, y0 + margin + inner)
            )
        } else {
            return (
                SIMD2<Float>(x0 + cellPx - margin, y0 + cellPx - margin),
                SIMD2<Float>(x0 + cellPx - margin - inner, y0 + cellPx - margin),
                SIMD2<Float>(x0 + cellPx - margin, y0 + cellPx - margin - inner)
            )
        }
    }

    private static func rasterizePhotoTriangle(
        p0: SIMD2<Float>, p1: SIMD2<Float>, p2: SIMD2<Float>,
        v0: SIMD3<Float>, v1: SIMD3<Float>, v2: SIMD3<Float>,
        view: CameraView,
        image: DecodedImage,
        scaleX: Float,
        scaleY: Float,
        atlas: inout [UInt8],
        atlasSize: Int
    ) {
        let minX = max(0, Int(floor(min(p0.x, min(p1.x, p2.x)))) - 1)
        let maxX = min(atlasSize - 1, Int(ceil(max(p0.x, max(p1.x, p2.x)))) + 1)
        let minY = max(0, Int(floor(min(p0.y, min(p1.y, p2.y)))) - 1)
        let maxY = min(atlasSize - 1, Int(ceil(max(p0.y, max(p1.y, p2.y)))) + 1)

        let denom = (p1.y - p2.y) * (p0.x - p2.x) + (p2.x - p1.x) * (p0.y - p2.y)
        guard abs(denom) > 1e-6 else { return }
        let invDenom = 1.0 / denom

        for py in minY...maxY {
            let fy = Float(py) + 0.5
            for px in minX...maxX {
                let fx = Float(px) + 0.5
                var w0 = ((p1.y - p2.y) * (fx - p2.x) + (p2.x - p1.x) * (fy - p2.y)) * invDenom
                var w1 = ((p2.y - p0.y) * (fx - p2.x) + (p0.x - p2.x) * (fy - p2.y)) * invDenom
                var w2 = 1.0 - w0 - w1

                // Allow 1px gutter dilation for seamless mip/bilinear sampling without bleeding across cells
                guard w0 >= -0.22 && w1 >= -0.22 && w2 >= -0.22 else { continue }
                w0 = max(0, w0); w1 = max(0, w1); w2 = max(0, w2)
                let sum = w0 + w1 + w2
                guard sum > 1e-6 else { continue }
                w0 /= sum; w1 /= sum; w2 /= sum

                let worldP = v0 * w0 + v1 * w1 + v2 * w2
                guard let uvPx = projectPoint(worldP, view: view) else { continue }
                let (r, g, b) = sampleBilinear(image: image, x: uvPx.x * scaleX, y: uvPx.y * scaleY)
                let outIdx = (py * atlasSize + px) * 4
                atlas[outIdx] = r
                atlas[outIdx + 1] = g
                atlas[outIdx + 2] = b
                atlas[outIdx + 3] = 255
            }
        }
    }

    private static func fillFlatTriangle(
        p0: SIMD2<Float>, p1: SIMD2<Float>, p2: SIMD2<Float>,
        rgb: (UInt8, UInt8, UInt8),
        atlas: inout [UInt8],
        atlasSize: Int
    ) {
        let minX = max(0, Int(floor(min(p0.x, min(p1.x, p2.x)))) - 1)
        let maxX = min(atlasSize - 1, Int(ceil(max(p0.x, max(p1.x, p2.x)))) + 1)
        let minY = max(0, Int(floor(min(p0.y, min(p1.y, p2.y)))) - 1)
        let maxY = min(atlasSize - 1, Int(ceil(max(p0.y, max(p1.y, p2.y)))) + 1)
        for py in minY...maxY {
            for px in minX...maxX {
                let idx = (py * atlasSize + px) * 4
                atlas[idx] = rgb.0
                atlas[idx + 1] = rgb.1
                atlas[idx + 2] = rgb.2
                atlas[idx + 3] = 255
            }
        }
    }

    private static func projectPoint(_ worldP: SIMD3<Float>, view: CameraView) -> SIMD2<Float>? {
        let camH = view.worldToCam * SIMD4<Float>(worldP.x, worldP.y, worldP.z, 1.0)
        let z = -camH.z
        guard z > 0.2 else { return nil }
        let proj = view.intrinsics * SIMD3<Float>(camH.x / z, -camH.y / z, 1.0)
        guard proj.x >= 1, proj.x < view.imgW - 1, proj.y >= 1, proj.y < view.imgH - 1 else { return nil }
        return SIMD2<Float>(proj.x, proj.y)
    }

    private static func sampleBilinear(image: DecodedImage, x: Float, y: Float) -> (UInt8, UInt8, UInt8) {
        let cx = min(max(x, 0), Float(image.width - 1))
        let cy = min(max(y, 0), Float(image.height - 1))
        let x0 = Int(floor(cx)), y0 = Int(floor(cy))
        let x1 = min(x0 + 1, image.width - 1), y1 = min(y0 + 1, image.height - 1)
        let tx = cx - Float(x0), ty = cy - Float(y0)

        let i00 = (y0 * image.width + x0) * 4
        let i10 = (y0 * image.width + x1) * 4
        let i01 = (y1 * image.width + x0) * 4
        let i11 = (y1 * image.width + x1) * 4

        func blend(_ c: Int) -> UInt8 {
            let top = Float(image.rgba[i00 + c]) * (1 - tx) + Float(image.rgba[i10 + c]) * tx
            let bot = Float(image.rgba[i01 + c]) * (1 - tx) + Float(image.rgba[i11 + c]) * tx
            return UInt8(clamping: Int((top * (1 - ty) + bot * ty).rounded()))
        }
        return (blend(0), blend(1), blend(2))
    }

    private static func readImageDimensions(url: URL) -> (width: Int, height: Int)? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let w = props[kCGImagePropertyPixelWidth] as? Int,
              let h = props[kCGImagePropertyPixelHeight] as? Int else {
            return nil
        }
        return (w, h)
    }

    private static func decodeRGBA(url: URL) -> DecodedImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            return nil
        }
        let w = cgImage.width, h = cgImage.height
        guard w > 0, h > 0 else { return nil }
        var rgba = [UInt8](repeating: 255, count: w * h * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        return DecodedImage(width: w, height: h, rgba: rgba)
    }

    private static func writePNG(rgba: [UInt8], size: Int, to url: URL) -> Bool {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let cgImage = CGImage(
                width: size,
                height: size,
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: size * 4,
                space: colorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: true,
                intent: .defaultIntent
              ),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            return false
        }
        CGImageDestinationAddImage(dest, cgImage, nil)
        return CGImageDestinationFinalize(dest)
    }

    private static func vec3(_ a: [Double]) -> SIMD3<Float> {
        SIMD3<Float>(Float(a[0]), Float(a[1]), Float(a[2]))
    }

    private static func make4x4(_ v: [Float]) -> simd_float4x4 {
        simd_float4x4(
            SIMD4<Float>(v[0], v[1], v[2], v[3]),
            SIMD4<Float>(v[4], v[5], v[6], v[7]),
            SIMD4<Float>(v[8], v[9], v[10], v[11]),
            SIMD4<Float>(v[12], v[13], v[14], v[15])
        )
    }

    private static func make3x3(_ v: [Float]) -> simd_float3x3 {
        simd_float3x3(
            SIMD3<Float>(v[0], v[1], v[2]),
            SIMD3<Float>(v[3], v[4], v[5]),
            SIMD3<Float>(v[6], v[7], v[8])
        )
    }
}

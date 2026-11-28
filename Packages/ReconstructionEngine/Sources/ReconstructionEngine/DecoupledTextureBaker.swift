import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import Accelerate
import simd
import JianshanDomain

/// Decoupled photorealistic texture baker (RFC v2.0 §5.4, Review R5):
/// 1. **Level 1 — Uniform-Density Connected Chart UV Parameterization** (zero-dependency Swift, decoupled from camera views):
///    Clusters normal-coherent triangles into contiguous charts, verifies 2D signed-area orientation & non-overlap
///    (auto-splitting flipped or self-overlapping sub-charts), projects each chart onto its local metric tangent plane
///    `(T, B)` (guaranteeing uniform world texels/meter), and shelf-packs with 4px gutter into a 4096² / 2048² atlas.
/// 2. **Level 2 — Per-Texel View Baking with Z-Buffer Occlusion, Dynamic Outlier Rejection & Linear-Space Harmonization**:
///    - 512px EXIF-corrected thumbnail pass for low-RAM outlier rejection, photometric MRF, and color harmonization
///    - Dynamic object outlier rejection (multi-view median linear-RGB consistency, ΔE > 0.22 rejection)
///    - Waechter MRF view selection (geometry dihedral + linear-RGB photometric seam cost)
///    - Per-texel 3D back-interpolation + half-res Z-buffer visibility check (with secondary view / 2× tolerance fallback)
///    - Strict `writtenMask` interior protection + 4px gutter dilation + exposure metadata pre-normalization & LAPACK gain solve.
public enum DecoupledTextureBaker {
    // Documented chart & baking constants (RFC v2.0 §5.4)
    private static let maxChartTriangles = 800
    private static let chartNormalCosThreshold: Float = 0.70
    private static let gutterPixels: Float = 4.0
    private static let thumbnailMaxPixelSize = 512
    private static let outlierDeltaEThreshold: Float = 0.22
    private static let exposureGainRange: ClosedRange<Float> = 0.75...1.32

    public struct BakedResult: Sendable {
        public let textureURL: URL
        public let uvURL: URL
        public let atlasSize: Int
        public let chartCount: Int
        public let texturedTriangleCount: Int
        public let perTriangleUVs: [Float]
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
        let exposureGain: Float
        let zBuffer: ViewDepthBuffer
    }

    private struct Chart {
        var triangles: [Int]
        var avgNormal: SIMD3<Float>
        var tangentU: SIMD3<Float>
        var tangentV: SIMD3<Float>
        var minU: Float
        var maxU: Float
        var minV: Float
        var maxV: Float
    }

    private struct DecodedImage {
        let width: Int
        let height: Int
        let rgba: [UInt8]
    }

    private struct SecondaryTexelJob {
        let px: Int
        let py: Int
        let worldP: SIMD3<Float>
    }

    public static func bake(
        mesh: TerrainMesh,
        keyframes: [KeyframeMeta],
        framesDirectory: URL,
        outputTextureURL: URL,
        outputUVURL: URL,
        atlasSize: Int = 4096
    ) -> BakedResult? {
        let triCount = mesh.triangles.count
        guard triCount > 0, !keyframes.isEmpty else { return nil }

        // 1. Prepare views + half-res Z-buffers + exposure pre-normalization gain
        let validDurs = keyframes.compactMap(\.exposureDuration).filter { $0 > 1e-5 }.sorted()
        let medianExp = validDurs.isEmpty ? nil : validDurs[validDurs.count / 2]

        var views: [CameraView] = []
        views.reserveCapacity(keyframes.count)
        for (idx, kf) in keyframes.enumerated() {
            guard kf.cameraTransform.count == 16, kf.intrinsics.count == 9 else { continue }
            let url = framesDirectory.appendingPathComponent(kf.highResImageFilename ?? kf.imageFilename)
            guard let dims = readImageDimensions(url: url), dims.width > 16, dims.height > 16 else { continue }
            let c2w = make4x4(kf.cameraTransform)
            let w2c = c2w.inverse
            let intr = make3x3(kf.intrinsics)
            let camPos = SIMD3<Float>(c2w.columns.3.x, c2w.columns.3.y, c2w.columns.3.z)
            let zBuf = ZBufferVisibilityPass.renderDepthBuffer(
                mesh: mesh, worldToCam: w2c, intrinsics: intr,
                sensorWidth: Float(dims.width), sensorHeight: Float(dims.height), targetWidth: 640
            )
            var expGain: Float = 1.0
            if let med = medianExp, let dur = kf.exposureDuration, dur > 1e-5 {
                expGain = simd_clamp(Float(med / dur), exposureGainRange.lowerBound, exposureGainRange.upperBound)
            }
            views.append(CameraView(
                index: idx, imageURL: url, camPos: camPos, worldToCam: w2c, intrinsics: intr,
                sharpness: Float(max(10.0, min(kf.sharpnessScore, 200.0))),
                imgW: Float(dims.width), imgH: Float(dims.height),
                exposureGain: expGain, zBuffer: zBuf
            ))
        }
        guard !views.isEmpty else { return nil }

        let verts = mesh.vertices.map { SIMD3<Float>(Float($0[0]), Float($0[1]), Float($0[2])) }
        var triNormals = [SIMD3<Float>](repeating: SIMD3<Float>(0, 1, 0), count: triCount)
        var triCenters = [SIMD3<Float>](repeating: .zero, count: triCount)
        for ti in 0..<triCount {
            let t = mesh.triangles[ti]
            guard t.0 < verts.count, t.1 < verts.count, t.2 < verts.count else { continue }
            let v0 = verts[t.0], v1 = verts[t.1], v2 = verts[t.2]
            triCenters[ti] = (v0 + v1 + v2) / 3.0
            let rawN = simd_cross(v1 - v0, v2 - v0)
            let l = simd_length(rawN)
            if l > 1e-7 { triNormals[ti] = rawN / l }
        }

        // Build triangle adjacency
        struct EdgeKey: Hashable { let a: Int; let b: Int }
        var edgeToTris: [EdgeKey: [Int]] = [:]
        edgeToTris.reserveCapacity(triCount * 2)
        for ti in 0..<triCount {
            let t = mesh.triangles[ti]
            for (u, v) in [(t.0, t.1), (t.1, t.2), (t.2, t.0)] {
                edgeToTris[EdgeKey(a: min(u, v), b: max(u, v)), default: []].append(ti)
            }
        }
        var triNeighbors = [[Int]](repeating: [], count: triCount)
        for list in edgeToTris.values where list.count == 2 {
            triNeighbors[list[0]].append(list[1])
            triNeighbors[list[1]].append(list[0])
        }

        // 2. LEVEL 1 (DECOUPLED): Normal-coherent charts with 2D flip/overlap auto-splitting & uniform texel density
        let effectiveAtlas = triCount < 4000 ? min(atlasSize, 2048) : atlasSize
        let (uvBuffer, atlasTris, chartCount) = buildUniformDensityChartUVs(
            verts: verts,
            triangles: mesh.triangles,
            triNormals: triNormals,
            triNeighbors: triNeighbors,
            atlasSize: effectiveAtlas
        )

        // Decode 512px EXIF-corrected thumbnails once for low-RAM outlier rejection, photometric MRF & harmonization
        var thumbs: [DecodedImage?] = views.map { view in
            autoreleasepool {
                decodeThumbnailRGBA(url: view.imageURL, maxPixelSize: thumbnailMaxPixelSize)
            }
        }

        // 3. LEVEL 2: Per-triangle visibility scoring + dynamic object linear-color outlier rejection
        var triCandidates = [[(viewIdx: Int, score: Float)]](repeating: [], count: triCount)
        var assignedView = [Int](repeating: -1, count: triCount)

        for ti in 0..<triCount {
            let t = mesh.triangles[ti]
            guard t.0 < verts.count, t.1 < verts.count, t.2 < verts.count else { continue }
            let v0 = verts[t.0], v1 = verts[t.1], v2 = verts[t.2]
            let center = triCenters[ti]
            let normal = triNormals[ti]

            var cands: [(viewIdx: Int, score: Float)] = []
            for vi in views.indices {
                let view = views[vi]
                guard let p0 = projectPoint(v0, view: view),
                      let p1 = projectPoint(v1, view: view),
                      let p2 = projectPoint(v2, view: view) else { continue }
                let toCam = view.camPos - center
                let dist = max(0.22, simd_length(toCam))
                let cosAngle = abs(simd_dot(normal, toCam / dist))
                guard cosAngle > 0.18 else { continue }
                guard view.zBuffer.isVisible(worldPoint: center, cosIncidence: cosAngle, relaxationMultiplier: 1.3) else { continue }

                let areaPx = abs((p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y)) * 0.5
                let nx = (p0.x + p1.x + p2.x) / (3.0 * view.imgW) - 0.5
                let ny = (p0.y + p1.y + p2.y) / (3.0 * view.imgH) - 0.5
                let rEdge = sqrt(nx * nx + ny * ny)
                let score = (cosAngle * cosAngle * sqrt(max(1.0, areaPx)) * pow(view.sharpness, 0.35)) / (1.0 + 0.35 * rEdge)
                cands.append((vi, score))
            }

            // Dynamic object linear-color outlier rejection (RFC §5.4.2):
            // Compare linear RGB across >= 3 visible views against per-channel median and reject ΔE > 0.22
            if cands.count >= 3 {
                var sampledColors: [(candIdx: Int, linRGB: SIMD3<Float>)] = []
                sampledColors.reserveCapacity(cands.count)
                for (ci, cand) in cands.enumerated() {
                    if let lin = sampleThumbnailLinearRGB(worldPoint: center, view: views[cand.viewIdx], thumb: thumbs[cand.viewIdx]) {
                        sampledColors.append((ci, lin))
                    }
                }
                if sampledColors.count >= 3 {
                    let medR = medianOf(sampledColors.map { $0.linRGB.x })
                    let medG = medianOf(sampledColors.map { $0.linRGB.y })
                    let medB = medianOf(sampledColors.map { $0.linRGB.z })
                    let medRGB = SIMD3<Float>(medR, medG, medB)

                    var filtered: [(viewIdx: Int, score: Float)] = []
                    var closestIdx = sampledColors[0].candIdx
                    var closestDist = Float.greatestFiniteMagnitude
                    for item in sampledColors {
                        let d = simd_length(item.linRGB - medRGB)
                        if d < closestDist {
                            closestDist = d
                            closestIdx = item.candIdx
                        }
                        if d <= outlierDeltaEThreshold {
                            filtered.append(cands[item.candIdx])
                        }
                    }
                    cands = filtered.isEmpty ? [cands[closestIdx]] : filtered
                }
            }

            if !cands.isEmpty {
                cands.sort { $0.score > $1.score }
                if cands.count > 4 { cands = Array(cands.prefix(4)) }
                let maxS = max(cands[0].score, 1e-5)
                triCandidates[ti] = cands.map { ($0.viewIdx, $0.score / maxS) }
                assignedView[ti] = cands[0].viewIdx
            }
        }

        // Waechter Potts MRF spatial view coherence (geometry dihedral + linear-RGB photometric seam cost)
        var nextAssigned = assignedView
        for _ in 0..<8 {
            for ti in 0..<triCount {
                let cands = triCandidates[ti]
                guard cands.count > 1 else { continue }
                let nbs = triNeighbors[ti]
                guard !nbs.isEmpty else { continue }
                var bestV = assignedView[ti]
                var bestObj: Float = -Float.greatestFiniteMagnitude
                for cand in cands {
                    var seamCost: Float = 0
                    var totalWeight: Float = 0
                    for nb in nbs {
                        let nbView = assignedView[nb]
                        let coplanarBoost: Float = simd_dot(triNormals[ti], triNormals[nb]) > 0.90 ? 2.0 : 1.0
                        totalWeight += coplanarBoost
                        if nbView >= 0 && nbView != cand.viewIdx {
                            // Linear-RGB photometric seam discrepancy at shared edge midpoint
                            let mid = 0.5 * (triCenters[ti] + triCenters[nb])
                            var photoPenalty: Float = 1.0
                            if let cA = sampleThumbnailLinearRGB(worldPoint: mid, view: views[cand.viewIdx], thumb: thumbs[cand.viewIdx]),
                               let cB = sampleThumbnailLinearRGB(worldPoint: mid, view: views[nbView], thumb: thumbs[nbView]) {
                                let deltaE = min(simd_length(cA - cB), 0.5)
                                photoPenalty = 1.0 + 3.0 * deltaE
                            }
                            seamCost += coplanarBoost * photoPenalty
                        }
                    }
                    let obj = cand.score - 0.95 * (seamCost / max(totalWeight, 1.0))
                    if obj > bestObj {
                        bestObj = obj
                        bestV = cand.viewIdx
                    }
                }
                nextAssigned[ti] = bestV
            }
            assignedView = nextAssigned
        }

        // 4. Solve linear-space per-view global RGB gain equalization using the 512px thumbnails
        let viewLinearGains = solveLinearColorHarmonization(
            views: views,
            thumbs: thumbs,
            triangles: mesh.triangles,
            triCenters: triCenters,
            triNeighbors: triNeighbors,
            assignedView: assignedView
        )
        // Release thumbnail cache before full-res rasterization to keep peak RAM strictly bounded
        thumbs.removeAll(keepingCapacity: false)

        // 5. Bucket triangles by assigned view and rasterize into atlas (strictly 1 full-res photo in RAM at a time)
        var buckets = [[Int]](repeating: [], count: views.count)
        var fallbackTris: [Int] = []
        for ti in 0..<triCount {
            let vIdx = assignedView[ti]
            if vIdx >= 0 { buckets[vIdx].append(ti) } else { fallbackTris.append(ti) }
        }

        var atlas = [UInt8](repeating: 0, count: effectiveAtlas * effectiveAtlas * 4)
        var writtenMask = [Bool](repeating: false, count: effectiveAtlas * effectiveAtlas)
        var secondaryJobs = [[SecondaryTexelJob]](repeating: [], count: views.count)
        var texturedCount = 0

        // Pass 5a: Primary view rasterization with per-texel Z-buffer occlusion check
        for vi in views.indices {
            let assigned = buckets[vi]
            guard !assigned.isEmpty else { continue }
            let view = views[vi]
            let gainRGB = viewLinearGains[vi] * view.exposureGain

            autoreleasepool {
                guard let decoded = decodeRGBA(url: view.imageURL) else {
                    fallbackTris.append(contentsOf: assigned)
                    return
                }
                let scaleX = Float(decoded.width) / view.imgW
                let scaleY = Float(decoded.height) / view.imgH

                for ti in assigned {
                    let t = mesh.triangles[ti]
                    let v0 = verts[t.0], v1 = verts[t.1], v2 = verts[t.2]
                    let (p0, p1, p2) = atlasTris[ti]
                    rasterizeTexelsLinear(
                        p0: p0, p1: p1, p2: p2,
                        v0: v0, v1: v1, v2: v2,
                        normal: triNormals[ti],
                        primaryView: view,
                        allViews: views,
                        candidateViews: triCandidates[ti],
                        image: decoded,
                        scaleX: scaleX, scaleY: scaleY,
                        linearGain: gainRGB,
                        atlas: &atlas,
                        writtenMask: &writtenMask,
                        secondaryJobs: &secondaryJobs,
                        atlasSize: effectiveAtlas
                    )
                    texturedCount += 1
                }
            }
        }

        // Pass 5b: Secondary view fallback for per-texel occluded pixels (1 full-res photo in RAM at a time)
        for vi in views.indices {
            let jobs = secondaryJobs[vi]
            guard !jobs.isEmpty else { continue }
            let view = views[vi]
            let gainRGB = viewLinearGains[vi] * view.exposureGain

            autoreleasepool {
                guard let decoded = decodeRGBA(url: view.imageURL) else { return }
                let scaleX = Float(decoded.width) / view.imgW
                let scaleY = Float(decoded.height) / view.imgH
                for job in jobs {
                    let pixIdx = job.py * effectiveAtlas + job.px
                    guard !writtenMask[pixIdx] else { continue }
                    guard let uvPx = projectPoint(job.worldP, view: view) else { continue }
                    let (sr, sg, sb) = sampleBilinear(image: decoded, x: uvPx.x * scaleX, y: uvPx.y * scaleY)
                    let outIdx = pixIdx * 4
                    atlas[outIdx] = linearToSRGB(sRGBToLinear(sr) * gainRGB.x)
                    atlas[outIdx + 1] = linearToSRGB(sRGBToLinear(sg) * gainRGB.y)
                    atlas[outIdx + 2] = linearToSRGB(sRGBToLinear(sb) * gainRGB.z)
                    atlas[outIdx + 3] = 255
                    writtenMask[pixIdx] = true
                }
            }
        }

        // Fallback fill for unviewed triangles
        let hasRGB = mesh.hasRGBColors
        for ti in fallbackTris {
            let t = mesh.triangles[ti]
            let (p0, p1, p2) = atlasTris[ti]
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
            fillFlatTriangle(p0: p0, p1: p1, p2: p2, rgb: rgb, atlas: &atlas, writtenMask: &writtenMask, atlasSize: effectiveAtlas)
        }

        // 4px Gutter Dilation to eliminate mipmap / bilinear seam bleeding
        dilateGutter(atlas: &atlas, writtenMask: &writtenMask, size: effectiveAtlas, passes: Int(gutterPixels))

        guard writePNG(rgba: atlas, size: effectiveAtlas, to: outputTextureURL) else { return nil }
        let uvData = uvBuffer.withUnsafeBufferPointer { Data(buffer: $0) }
        guard (try? uvData.write(to: outputUVURL, options: .atomic)) != nil else { return nil }

        JianshanLog.reconstruction.info("DecoupledTextureBaker: \(effectiveAtlas)x\(effectiveAtlas), \(chartCount) charts, \(texturedCount)/\(triCount) tris")
        return BakedResult(
            textureURL: outputTextureURL,
            uvURL: outputUVURL,
            atlasSize: effectiveAtlas,
            chartCount: chartCount,
            texturedTriangleCount: texturedCount,
            perTriangleUVs: uvBuffer
        )
    }

    // MARK: - Level 1: Uniform-Density Connected Chart UV Parameterization with Flip/Overlap Auto-Split

    private static func buildUniformDensityChartUVs(
        verts: [SIMD3<Float>],
        triangles: [(Int, Int, Int)],
        triNormals: [SIMD3<Float>],
        triNeighbors: [[Int]],
        atlasSize: Int
    ) -> (uvBuffer: [Float], atlasTris: [(SIMD2<Float>, SIMD2<Float>, SIMD2<Float>)], chartCount: Int) {
        let triCount = triangles.count
        var visited = [Bool](repeating: false, count: triCount)
        var rawCharts: [Chart] = []

        for start in 0..<triCount where !visited[start] {
            visited[start] = true
            var queue = [start]
            var head = 0
            var normalSum = triNormals[start]
            var members: [Int] = []

            while head < queue.count {
                let curr = queue[head]
                head += 1
                members.append(curr)
                let avgN = simd_normalize(normalSum)
                for nb in triNeighbors[curr] where !visited[nb] {
                    if simd_dot(triNormals[nb], avgN) >= chartNormalCosThreshold && members.count < maxChartTriangles {
                        visited[nb] = true
                        normalSum += triNormals[nb]
                        queue.append(nb)
                    }
                }
            }
            rawCharts.append(makeChart(members: members, verts: verts, triangles: triangles, triNormals: triNormals))
        }

        // Verify 2D signed-area orientation and non-overlap; auto-split any flipped or self-overlapping charts
        var charts: [Chart] = []
        charts.reserveCapacity(rawCharts.count)
        for chart in rawCharts {
            let validated = splitFlippedOrOverlappingChart(
                chart, verts: verts, triangles: triangles, triNormals: triNormals, depth: 0
            )
            charts.append(contentsOf: validated)
        }

        // Sort charts by bounding height descending for efficient shelf packing
        charts.sort { ($0.maxV - $0.minV) > ($1.maxV - $1.minV) }

        // Binary search uniform world texels-per-meter scale so all charts fit cleanly with 4px gutter
        let pad = gutterPixels
        let totalWorldArea = charts.reduce(Float(0)) { $0 + ($1.maxU - $1.minU) * ($1.maxV - $1.minV) }
        var hiScale = sqrt((Float(atlasSize * atlasSize) * 0.85) / max(totalWorldArea, 1e-4))
        var loScale: Float = 10.0
        var bestPlacements: [(x: Float, y: Float)] = Array(repeating: (0, 0), count: charts.count)
        var bestScale = loScale

        func tryPack(scale: Float) -> [(x: Float, y: Float)]? {
            var curX = pad, curY = pad, rowH: Float = 0
            var out: [(Float, Float)] = []
            out.reserveCapacity(charts.count)
            let limit = Float(atlasSize) - pad
            for c in charts {
                let w = max(2.0, (c.maxU - c.minU) * scale)
                let h = max(2.0, (c.maxV - c.minV) * scale)
                if curX + w > limit {
                    curX = pad
                    curY += rowH + pad
                    rowH = 0
                }
                if curX + w > limit || curY + h > limit { return nil }
                out.append((curX, curY))
                curX += w + pad
                rowH = max(rowH, h)
            }
            return out
        }

        for _ in 0..<12 {
            let mid = 0.5 * (loScale + hiScale)
            if let placed = tryPack(scale: mid) {
                bestScale = mid
                bestPlacements = placed
                loScale = mid
            } else {
                hiScale = mid
            }
        }
        if bestScale == loScale {
            var fallbackScale = loScale
            while fallbackScale > 1.0 {
                fallbackScale *= 0.5
                if let placed = tryPack(scale: fallbackScale) {
                    bestScale = fallbackScale
                    bestPlacements = placed
                    break
                }
            }
        }

        var uvBuffer = [Float](repeating: 0, count: triCount * 6)
        var atlasTris = [(SIMD2<Float>, SIMD2<Float>, SIMD2<Float>)](repeating: (.zero, .zero, .zero), count: triCount)
        let invAtlas = 1.0 / Float(atlasSize)

        for (ci, chart) in charts.enumerated() {
            let origin = bestPlacements[ci]
            for ti in chart.triangles {
                let t = triangles[ti]
                guard t.0 < verts.count, t.1 < verts.count, t.2 < verts.count else { continue }
                let mapVert = { (vi: Int) -> SIMD2<Float> in
                    let u = origin.x + (simd_dot(verts[vi], chart.tangentU) - chart.minU) * bestScale
                    let v = origin.y + (simd_dot(verts[vi], chart.tangentV) - chart.minV) * bestScale
                    return SIMD2<Float>(min(Float(atlasSize - 1), max(0, u)), min(Float(atlasSize - 1), max(0, v)))
                }
                let p0 = mapVert(t.0), p1 = mapVert(t.1), p2 = mapVert(t.2)
                atlasTris[ti] = (p0, p1, p2)
                let base = ti * 6
                uvBuffer[base + 0] = p0.x * invAtlas
                uvBuffer[base + 1] = 1.0 - p0.y * invAtlas
                uvBuffer[base + 2] = p1.x * invAtlas
                uvBuffer[base + 3] = 1.0 - p1.y * invAtlas
                uvBuffer[base + 4] = p2.x * invAtlas
                uvBuffer[base + 5] = 1.0 - p2.y * invAtlas
            }
        }
        return (uvBuffer, atlasTris, charts.count)
    }

    private static func makeChart(
        members: [Int],
        verts: [SIMD3<Float>],
        triangles: [(Int, Int, Int)],
        triNormals: [SIMD3<Float>]
    ) -> Chart {
        var normalSum = SIMD3<Float>.zero
        for ti in members { normalSum += triNormals[ti] }
        let avgN = simd_length(normalSum) > 1e-6 ? simd_normalize(normalSum) : SIMD3<Float>(0, 1, 0)
        let ref = abs(avgN.y) < 0.9 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
        let tU = simd_normalize(simd_cross(ref, avgN))
        let tV = simd_normalize(simd_cross(avgN, tU))

        var minU = Float.greatestFiniteMagnitude, maxU = -Float.greatestFiniteMagnitude
        var minV = Float.greatestFiniteMagnitude, maxV = -Float.greatestFiniteMagnitude
        for ti in members {
            let t = triangles[ti]
            for vi in [t.0, t.1, t.2] where vi < verts.count {
                let u = simd_dot(verts[vi], tU)
                let v = simd_dot(verts[vi], tV)
                minU = min(minU, u); maxU = max(maxU, u)
                minV = min(minV, v); maxV = max(maxV, v)
            }
        }
        return Chart(
            triangles: members, avgNormal: avgN, tangentU: tU, tangentV: tV,
            minU: minU, maxU: max(maxU, minU + 1e-4), minV: minV, maxV: max(maxV, minV + 1e-4)
        )
    }

    /// Detects flipped 2D signed-area triangles or 2D self-overlaps inside a chart and splits into clean sub-charts.
    private static func splitFlippedOrOverlappingChart(
        _ chart: Chart,
        verts: [SIMD3<Float>],
        triangles: [(Int, Int, Int)],
        triNormals: [SIMD3<Float>],
        depth: Int
    ) -> [Chart] {
        guard chart.triangles.count > 1 else { return [chart] }

        // Step A: Peel off any triangles whose 2D projection has non-positive signed area (flipped)
        var positive: [Int] = []
        var flipped: [Int] = []
        positive.reserveCapacity(chart.triangles.count)
        for ti in chart.triangles {
            let t = triangles[ti]
            guard t.0 < verts.count, t.1 < verts.count, t.2 < verts.count else { continue }
            let p0 = SIMD2<Float>(simd_dot(verts[t.0], chart.tangentU), simd_dot(verts[t.0], chart.tangentV))
            let p1 = SIMD2<Float>(simd_dot(verts[t.1], chart.tangentU), simd_dot(verts[t.1], chart.tangentV))
            let p2 = SIMD2<Float>(simd_dot(verts[t.2], chart.tangentU), simd_dot(verts[t.2], chart.tangentV))
            let signedArea2 = (p1.x - p0.x) * (p2.y - p0.y) - (p2.x - p0.x) * (p1.y - p0.y)
            if signedArea2 > 1e-9 {
                positive.append(ti)
            } else {
                flipped.append(ti)
            }
        }

        if !flipped.isEmpty && !positive.isEmpty && depth < 5 {
            let cPos = makeChart(members: positive, verts: verts, triangles: triangles, triNormals: triNormals)
            let cFlip = makeChart(members: flipped, verts: verts, triangles: triangles, triNormals: triNormals)
            return splitFlippedOrOverlappingChart(cPos, verts: verts, triangles: triangles, triNormals: triNormals, depth: depth + 1)
                + splitFlippedOrOverlappingChart(cFlip, verts: verts, triangles: triangles, triNormals: triNormals, depth: depth + 1)
        }

        // Step B: Fast 2D grid-bucketed self-overlap detection among non-adjacent triangles
        guard depth < 4 else { return [chart] }
        let hasOverlap = chartHas2DSelfOverlap(chart, verts: verts, triangles: triangles)
        guard hasOverlap else { return [chart] }

        // Split chart along its longer 2D UV axis into two clean sub-charts
        let splitByU = (chart.maxU - chart.minU) >= (chart.maxV - chart.minV)
        let midVal = splitByU ? 0.5 * (chart.minU + chart.maxU) : 0.5 * (chart.minV + chart.maxV)
        var left: [Int] = []
        var right: [Int] = []
        for ti in chart.triangles {
            let t = triangles[ti]
            guard t.0 < verts.count, t.1 < verts.count, t.2 < verts.count else { continue }
            let c3 = (verts[t.0] + verts[t.1] + verts[t.2]) / 3.0
            let coord = splitByU ? simd_dot(c3, chart.tangentU) : simd_dot(c3, chart.tangentV)
            if coord <= midVal { left.append(ti) } else { right.append(ti) }
        }
        guard !left.isEmpty && !right.isEmpty else { return [chart] }
        let cL = makeChart(members: left, verts: verts, triangles: triangles, triNormals: triNormals)
        let cR = makeChart(members: right, verts: verts, triangles: triangles, triNormals: triNormals)
        return splitFlippedOrOverlappingChart(cL, verts: verts, triangles: triangles, triNormals: triNormals, depth: depth + 1)
            + splitFlippedOrOverlappingChart(cR, verts: verts, triangles: triangles, triNormals: triNormals, depth: depth + 1)
    }

    private static func chartHas2DSelfOverlap(
        _ chart: Chart,
        verts: [SIMD3<Float>],
        triangles: [(Int, Int, Int)]
    ) -> Bool {
        let count = chart.triangles.count
        guard count > 1 else { return false }

        struct Tri2D {
            let v0: Int; let v1: Int; let v2: Int
            let p0: SIMD2<Float>; let p1: SIMD2<Float>; let p2: SIMD2<Float>
            let minX: Float; let maxX: Float; let minY: Float; let maxY: Float
        }

        let spanU = max(chart.maxU - chart.minU, 1e-4)
        let spanV = max(chart.maxV - chart.minV, 1e-4)
        let gridN = 8
        var buckets = [[Int]](repeating: [], count: gridN * gridN)
        var tris2D: [Tri2D] = []
        tris2D.reserveCapacity(count)

        for (idx, ti) in chart.triangles.enumerated() {
            let t = triangles[ti]
            guard t.0 < verts.count, t.1 < verts.count, t.2 < verts.count else { continue }
            let p0 = SIMD2<Float>(simd_dot(verts[t.0], chart.tangentU), simd_dot(verts[t.0], chart.tangentV))
            let p1 = SIMD2<Float>(simd_dot(verts[t.1], chart.tangentU), simd_dot(verts[t.1], chart.tangentV))
            let p2 = SIMD2<Float>(simd_dot(verts[t.2], chart.tangentU), simd_dot(verts[t.2], chart.tangentV))
            let minX = min(p0.x, min(p1.x, p2.x)), maxX = max(p0.x, max(p1.x, p2.x))
            let minY = min(p0.y, min(p1.y, p2.y)), maxY = max(p0.y, max(p1.y, p2.y))
            tris2D.append(Tri2D(v0: t.0, v1: t.1, v2: t.2, p0: p0, p1: p1, p2: p2, minX: minX, maxX: maxX, minY: minY, maxY: maxY))

            let gx0 = max(0, min(gridN - 1, Int(((minX - chart.minU) / spanU) * Float(gridN))))
            let gx1 = max(0, min(gridN - 1, Int(((maxX - chart.minU) / spanU) * Float(gridN))))
            let gy0 = max(0, min(gridN - 1, Int(((minY - chart.minV) / spanV) * Float(gridN))))
            let gy1 = max(0, min(gridN - 1, Int(((maxY - chart.minV) / spanV) * Float(gridN))))
            for gy in gy0...gy1 {
                for gx in gx0...gx1 {
                    buckets[gy * gridN + gx].append(idx)
                }
            }
        }

        for bucket in buckets where bucket.count > 1 {
            let limit = min(bucket.count, 32)
            for a in 0..<limit {
                let ta = tris2D[bucket[a]]
                for b in (a + 1)..<limit {
                    let tb = tris2D[bucket[b]]
                    // Skip triangles sharing any vertex (adjacent)
                    if ta.v0 == tb.v0 || ta.v0 == tb.v1 || ta.v0 == tb.v2 ||
                       ta.v1 == tb.v0 || ta.v1 == tb.v1 || ta.v1 == tb.v2 ||
                       ta.v2 == tb.v0 || ta.v2 == tb.v1 || ta.v2 == tb.v2 {
                        continue
                    }
                    // AABB quick reject
                    if ta.maxX <= tb.minX || tb.maxX <= ta.minX || ta.maxY <= tb.minY || tb.maxY <= ta.minY {
                        continue
                    }
                    // Check centroid containment strictly inside opposite triangle
                    let cA = (ta.p0 + ta.p1 + ta.p2) / 3.0
                    let cB = (tb.p0 + tb.p1 + tb.p2) / 3.0
                    if pointStrictlyInTriangle2D(cA, tb.p0, tb.p1, tb.p2) ||
                       pointStrictlyInTriangle2D(cB, ta.p0, ta.p1, ta.p2) {
                        return true
                    }
                }
            }
        }
        return false
    }

    @inline(__always)
    private static func pointStrictlyInTriangle2D(
        _ p: SIMD2<Float>,
        _ a: SIMD2<Float>, _ b: SIMD2<Float>, _ c: SIMD2<Float>
    ) -> Bool {
        let d1 = (p.x - b.x) * (a.y - b.y) - (a.x - b.x) * (p.y - b.y)
        let d2 = (p.x - c.x) * (b.y - c.y) - (b.x - c.x) * (p.y - c.y)
        let d3 = (p.x - a.x) * (c.y - a.y) - (c.x - a.x) * (p.y - a.y)
        let eps: Float = 1e-6
        return (d1 > eps && d2 > eps && d3 > eps) || (d1 < -eps && d2 < -eps && d3 < -eps)
    }

    // MARK: - Linear-Space Global Color Harmonization (Accelerate LAPACK sposv_, 512px thumbnails)

    private static func solveLinearColorHarmonization(
        views: [CameraView],
        thumbs: [DecodedImage?],
        triangles: [(Int, Int, Int)],
        triCenters: [SIMD3<Float>],
        triNeighbors: [[Int]],
        assignedView: [Int]
    ) -> [SIMD3<Float>] {
        let kCount = views.count
        let identity = [SIMD3<Float>](repeating: SIMD3<Float>(1, 1, 1), count: kCount)
        guard kCount >= 2 && kCount <= 96 else { return identity }

        var seamSamples: [(vi: Int, vj: Int, pos: SIMD3<Float>)] = []
        for ti in triangles.indices {
            let vi = assignedView[ti]
            guard vi >= 0 else { continue }
            for nb in triNeighbors[ti] where nb > ti {
                let vj = assignedView[nb]
                guard vj >= 0 && vj != vi else { continue }
                seamSamples.append((vi, vj, 0.5 * (triCenters[ti] + triCenters[nb])))
            }
        }
        guard !seamSamples.isEmpty else { return identity }
        let strideStep = max(1, seamSamples.count / 400)
        let sampled = stride(from: 0, to: seamSamples.count, by: strideStep).map { seamSamples[$0] }

        // Flat array of seam color pairs sampled from already-decoded 512px thumbnails
        var seamColors = [(cI: SIMD3<Float>?, cJ: SIMD3<Float>?)](repeating: (nil, nil), count: sampled.count)
        for (sIdx, item) in sampled.enumerated() {
            let cI = sampleThumbnailLinearRGB(worldPoint: item.pos, view: views[item.vi], thumb: thumbs[item.vi])
            let cJ = sampleThumbnailLinearRGB(worldPoint: item.pos, view: views[item.vj], thumb: thumbs[item.vj])
            seamColors[sIdx] = (cI, cJ)
        }

        // Solve 3 independent K x K SPD normal equations (R, G, B) for linear gains g_k
        var outGains = identity
        let priorLambda: Float = 0.25
        for ch in 0..<3 {
            var hMat = [Float](repeating: 0, count: kCount * kCount)
            var rhs = [Float](repeating: 0, count: kCount)
            for k in 0..<kCount {
                hMat[k * kCount + k] = priorLambda
                rhs[k] = priorLambda // prior: g_k == 1.0
            }
            for (sIdx, item) in sampled.enumerated() {
                guard let cI = seamColors[sIdx].cI?[ch],
                      let cJ = seamColors[sIdx].cJ?[ch],
                      cI > 0.02 && cJ > 0.02 else { continue }
                let i = item.vi, j = item.vj
                hMat[i * kCount + i] += cI * cI
                hMat[j * kCount + j] += cJ * cJ
                hMat[j * kCount + i] -= cI * cJ
                hMat[i * kCount + j] -= cI * cJ
            }
            var uplo: CChar = Int8(UInt8(ascii: "U"))
            var n = __LAPACK_int(kCount)
            var nrhs = __LAPACK_int(1)
            var lda = __LAPACK_int(kCount)
            var ldb = __LAPACK_int(kCount)
            var info: __LAPACK_int = 0
            sposv_(&uplo, &n, &nrhs, &hMat, &lda, &rhs, &ldb, &info)
            if info == 0 {
                for k in 0..<kCount where rhs[k].isFinite {
                    outGains[k][ch] = simd_clamp(rhs[k], exposureGainRange.lowerBound, exposureGainRange.upperBound)
                }
            }
        }
        return outGains
    }

    // MARK: - Per-Texel Linear Rasterization (with Per-Texel Z-Buffer Occlusion & Strict writtenMask)

    private static func rasterizeTexelsLinear(
        p0: SIMD2<Float>, p1: SIMD2<Float>, p2: SIMD2<Float>,
        v0: SIMD3<Float>, v1: SIMD3<Float>, v2: SIMD3<Float>,
        normal: SIMD3<Float>,
        primaryView: CameraView,
        allViews: [CameraView],
        candidateViews: [(viewIdx: Int, score: Float)],
        image: DecodedImage,
        scaleX: Float, scaleY: Float,
        linearGain: SIMD3<Float>,
        atlas: inout [UInt8],
        writtenMask: inout [Bool],
        secondaryJobs: inout [[SecondaryTexelJob]],
        atlasSize: Int
    ) {
        let minX = max(0, Int(floor(min(p0.x, min(p1.x, p2.x)))))
        let maxX = min(atlasSize - 1, Int(ceil(max(p0.x, max(p1.x, p2.x)))))
        let minY = max(0, Int(floor(min(p0.y, min(p1.y, p2.y)))))
        let maxY = min(atlasSize - 1, Int(ceil(max(p0.y, max(p1.y, p2.y)))))

        let denom = (p1.y - p2.y) * (p0.x - p2.x) + (p2.x - p1.x) * (p0.y - p2.y)
        guard abs(denom) > 1e-6 else { return }
        let invD = 1.0 / denom

        for py in minY...maxY {
            let fy = Float(py) + 0.5
            for px in minX...maxX {
                let pixIdx = py * atlasSize + px
                guard !writtenMask[pixIdx] else { continue }

                let fx = Float(px) + 0.5
                var w0 = ((p1.y - p2.y) * (fx - p2.x) + (p2.x - p1.x) * (fy - p2.y)) * invD
                var w1 = ((p2.y - p0.y) * (fx - p2.x) + (p0.x - p2.x) * (fy - p2.y)) * invD
                var w2 = 1.0 - w0 - w1
                // Strict interior only (rely on 4px dilateGutter for seams; never overwrite neighbor charts)
                guard w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 else { continue }
                w0 = max(0, w0); w1 = max(0, w1); w2 = max(0, w2)
                let sum = w0 + w1 + w2
                guard sum > 1e-6 else { continue }
                w0 /= sum; w1 /= sum; w2 /= sum

                let worldP = v0 * w0 + v1 * w1 + v2 * w2
                let toCam = primaryView.camPos - worldP
                let dist = max(0.15, simd_length(toCam))
                let cosInc = abs(simd_dot(normal, toCam / dist))

                // Per-texel Z-buffer occlusion check (RFC §5.4.2)
                let visiblePrimary = primaryView.zBuffer.isVisible(
                    worldPoint: worldP, cosIncidence: cosInc, relaxationMultiplier: 1.0
                )
                if !visiblePrimary {
                    // Try secondary candidate view that sees this texel cleanly
                    var routedToSecondary = false
                    for cand in candidateViews where cand.viewIdx != primaryView.index {
                        let secView = allViews[cand.viewIdx]
                        let secToCam = secView.camPos - worldP
                        let secCos = abs(simd_dot(normal, secToCam / max(0.15, simd_length(secToCam))))
                        if secCos > 0.18,
                           secView.zBuffer.isVisible(worldPoint: worldP, cosIncidence: secCos, relaxationMultiplier: 1.2) {
                            secondaryJobs[cand.viewIdx].append(SecondaryTexelJob(px: px, py: py, worldP: worldP))
                            routedToSecondary = true
                            break
                        }
                    }
                    if routedToSecondary { continue }
                    // Last resort: 2x relaxed tolerance on primary view; if still occluded, skip to prevent ghosting
                    guard primaryView.zBuffer.isVisible(
                        worldPoint: worldP, cosIncidence: cosInc, relaxationMultiplier: 2.0
                    ) else { continue }
                }

                guard let uvPx = projectPoint(worldP, view: primaryView) else { continue }
                let (sr, sg, sb) = sampleBilinear(image: image, x: uvPx.x * scaleX, y: uvPx.y * scaleY)
                let outIdx = pixIdx * 4
                atlas[outIdx] = linearToSRGB(sRGBToLinear(sr) * linearGain.x)
                atlas[outIdx + 1] = linearToSRGB(sRGBToLinear(sg) * linearGain.y)
                atlas[outIdx + 2] = linearToSRGB(sRGBToLinear(sb) * linearGain.z)
                atlas[outIdx + 3] = 255
                writtenMask[pixIdx] = true
            }
        }
    }

    private static func fillFlatTriangle(
        p0: SIMD2<Float>, p1: SIMD2<Float>, p2: SIMD2<Float>,
        rgb: (UInt8, UInt8, UInt8),
        atlas: inout [UInt8],
        writtenMask: inout [Bool],
        atlasSize: Int
    ) {
        let minX = max(0, Int(floor(min(p0.x, min(p1.x, p2.x)))))
        let maxX = min(atlasSize - 1, Int(ceil(max(p0.x, max(p1.x, p2.x)))))
        let minY = max(0, Int(floor(min(p0.y, min(p1.y, p2.y)))))
        let maxY = min(atlasSize - 1, Int(ceil(max(p0.y, max(p1.y, p2.y)))))
        for py in minY...maxY {
            for px in minX...maxX {
                let pIdx = py * atlasSize + px
                guard !writtenMask[pIdx] else { continue }
                let idx = pIdx * 4
                atlas[idx] = rgb.0; atlas[idx + 1] = rgb.1; atlas[idx + 2] = rgb.2; atlas[idx + 3] = 255
                writtenMask[pIdx] = true
            }
        }
    }

    private static func dilateGutter(atlas: inout [UInt8], writtenMask: inout [Bool], size: Int, passes: Int) {
        var nextMask = writtenMask
        var nextAtlas = atlas
        let offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        for _ in 0..<passes {
            for y in 1..<(size - 1) {
                for x in 1..<(size - 1) {
                    let idx = y * size + x
                    guard !writtenMask[idx] else { continue }
                    var r = 0, g = 0, b = 0, n = 0
                    for (dx, dy) in offsets {
                        let nb = (y + dy) * size + (x + dx)
                        if writtenMask[nb] {
                            let off = nb * 4
                            r += Int(atlas[off]); g += Int(atlas[off + 1]); b += Int(atlas[off + 2])
                            n += 1
                        }
                    }
                    if n > 0 {
                        let off = idx * 4
                        nextAtlas[off] = UInt8(r / n)
                        nextAtlas[off + 1] = UInt8(g / n)
                        nextAtlas[off + 2] = UInt8(b / n)
                        nextAtlas[off + 3] = 255
                        nextMask[idx] = true
                    }
                }
            }
            atlas = nextAtlas
            writtenMask = nextMask
        }
    }

    // MARK: - Helpers (Thumbnails, EXIF Orientation, Linear Color, Projection)

    @inline(__always)
    private static func sampleThumbnailLinearRGB(
        worldPoint: SIMD3<Float>,
        view: CameraView,
        thumb: DecodedImage?
    ) -> SIMD3<Float>? {
        guard let img = thumb, let uv = projectPoint(worldPoint, view: view) else { return nil }
        let sx = Float(img.width) / view.imgW
        let sy = Float(img.height) / view.imgH
        let (r, g, b) = sampleBilinear(image: img, x: uv.x * sx, y: uv.y * sy)
        return SIMD3<Float>(sRGBToLinear(r), sRGBToLinear(g), sRGBToLinear(b)) * view.exposureGain
    }

    @inline(__always)
    private static func medianOf(_ values: [Float]) -> Float {
        let s = values.sorted()
        let mid = s.count / 2
        return s.count % 2 == 0 ? 0.5 * (s[mid - 1] + s[mid]) : s[mid]
    }

    @inline(__always)
    private static func sRGBToLinear(_ byte: UInt8) -> Float {
        let c = Float(byte) / 255.0
        return c <= 0.04045 ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4)
    }

    @inline(__always)
    private static func linearToSRGB(_ v: Float) -> UInt8 {
        let c = simd_clamp(v, 0.0, 1.0)
        let s = c <= 0.0031308 ? (c * 12.92) : (1.055 * pow(c, 1.0 / 2.4) - 0.055)
        return UInt8(clamping: Int((s * 255.0).rounded()))
    }

    @inline(__always)
    private static func projectPoint(_ worldP: SIMD3<Float>, view: CameraView) -> SIMD2<Float>? {
        let camH = view.worldToCam * SIMD4<Float>(worldP.x, worldP.y, worldP.z, 1.0)
        let z = -camH.z
        guard z > 0.15 && z < 12.0 else { return nil }
        let p = view.intrinsics * SIMD3<Float>(camH.x / z, -camH.y / z, 1.0)
        guard p.x >= 2 && p.x < view.imgW - 2 && p.y >= 2 && p.y < view.imgH - 2 else { return nil }
        return SIMD2<Float>(p.x, p.y)
    }

    @inline(__always)
    private static func sampleBilinear(image: DecodedImage, x: Float, y: Float) -> (UInt8, UInt8, UInt8) {
        let x0 = max(0, min(image.width - 2, Int(floor(x))))
        let y0 = max(0, min(image.height - 2, Int(floor(y))))
        let fx = max(0, min(1, x - Float(x0)))
        let fy = max(0, min(1, y - Float(y0)))
        let i00 = (y0 * image.width + x0) * 4
        let i10 = (y0 * image.width + (x0 + 1)) * 4
        let i01 = ((y0 + 1) * image.width + x0) * 4
        let i11 = ((y0 + 1) * image.width + (x0 + 1)) * 4
        let w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy
        let r = Float(image.rgba[i00]) * w00 + Float(image.rgba[i10]) * w10 + Float(image.rgba[i01]) * w01 + Float(image.rgba[i11]) * w11
        let g = Float(image.rgba[i00 + 1]) * w00 + Float(image.rgba[i10 + 1]) * w10 + Float(image.rgba[i01 + 1]) * w01 + Float(image.rgba[i11 + 1]) * w11
        let b = Float(image.rgba[i00 + 2]) * w00 + Float(image.rgba[i10 + 2]) * w10 + Float(image.rgba[i01 + 2]) * w01 + Float(image.rgba[i11 + 2]) * w11
        return (UInt8(clamping: Int(r.rounded())), UInt8(clamping: Int(g.rounded())), UInt8(clamping: Int(b.rounded())))
    }

    private static func readImageDimensions(url: URL) -> (width: Int, height: Int)? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let w = props[kCGImagePropertyPixelWidth] as? Int,
              let h = props[kCGImagePropertyPixelHeight] as? Int else { return nil }
        let orientation = (props[kCGImagePropertyOrientation] as? UInt32) ?? 1
        // EXIF orientations 5..8 rotate 90° / 270°
        if orientation >= 5 && orientation <= 8 {
            return (h, w)
        }
        return (w, h)
    }

    private static func decodeThumbnailRGBA(url: URL, maxPixelSize: Int) -> DecodedImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize
        ]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
        return rasterizeCGImage(cg)
    }

    private static func decodeRGBA(url: URL) -> DecodedImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any]
        let orientation = (props?[kCGImagePropertyOrientation] as? UInt32) ?? 1
        let cg: CGImage?
        if orientation > 1,
           let w = props?[kCGImagePropertyPixelWidth] as? Int,
           let h = props?[kCGImagePropertyPixelHeight] as? Int {
            let opts: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceThumbnailMaxPixelSize: max(w, h)
            ]
            cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary)
        } else {
            cg = CGImageSourceCreateImageAtIndex(src, 0, nil)
        }
        guard let image = cg else { return nil }
        return rasterizeCGImage(image)
    }

    private static func rasterizeCGImage(_ cg: CGImage) -> DecodedImage? {
        let w = cg.width, h = cg.height
        guard w > 0, h > 0 else { return nil }
        var rgba = [UInt8](repeating: 255, count: w * h * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
            space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        return DecodedImage(width: w, height: h, rgba: rgba)
    }

    private static func writePNG(rgba: [UInt8], size: Int, to url: URL) -> Bool {
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let cg = CGImage(
                width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: size * 4,
                space: cs, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
              ),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            return false
        }
        CGImageDestinationAddImage(dest, cg, nil)
        return CGImageDestinationFinalize(dest)
    }

    private static func make4x4(_ a: [Float]) -> simd_float4x4 {
        simd_float4x4(
            SIMD4<Float>(a[0], a[1], a[2], a[3]),
            SIMD4<Float>(a[4], a[5], a[6], a[7]),
            SIMD4<Float>(a[8], a[9], a[10], a[11]),
            SIMD4<Float>(a[12], a[13], a[14], a[15])
        )
    }

    private static func make3x3(_ a: [Float]) -> simd_float3x3 {
        simd_float3x3(
            SIMD3<Float>(a[0], a[1], a[2]),
            SIMD3<Float>(a[3], a[4], a[5]),
            SIMD3<Float>(a[6], a[7], a[8])
        )
    }
}

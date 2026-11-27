import Foundation
import simd
import JianshanDomain
import ProjectStorage

/// Progressive 4-stage terrain reconstructor designed to eliminate ARKit depth spikes
/// and deliver flat planes, crisp slopes, and real photographic RGB surfaces:
///   Stage 1: MAD elevation clamping + k-NN Statistical Outlier Removal (SOR)
///   Stage 2: IMU gravity auto-leveling
///   Stage 3: Structured RGB heightfield meshing with gap filling
///   Stage 4: Multi-pass edge-preserving bilateral surface smoothing (4 iterations)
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

    /// Removes extreme elevation spikes (MAD) and isolated spatial outliers (k-NN SOR).
    public func filterOutliers(
        points: [[Double]],
        colors: [[UInt8]]
    ) -> (points: [[Double]], colors: [[UInt8]]) {
        guard points.count >= 12 else { return (points, colors) }
        let hasColor = colors.count == points.count

        // 1. Robust MAD elevation clamping (eliminates multi-meter single-frame ARKit spikes)
        let ys = points.map { $0[1] }.sorted()
        let medY = ys[ys.count / 2]
        let absDevs = ys.map { abs($0 - medY) }.sorted()
        let madY = max(absDevs[absDevs.count / 2] * 1.4826, 0.08)
        let yThreshold = max(3.0 * madY, 0.45)

        var keptIndices: [Int] = []
        keptIndices.reserveCapacity(points.count)
        for i in points.indices {
            if abs(points[i][1] - medY) <= yThreshold {
                keptIndices.append(i)
            }
        }
        if keptIndices.count < 9 { return (points, colors) }

        // 2. k-NN Statistical Outlier Removal (SOR, k = 6) on capped sample for fast mobile runtime
        let k = min(6, keptIndices.count - 1)
        let strideStep = max(1, keptIndices.count / 1200)
        let refIndices = stride(from: 0, to: keptIndices.count, by: strideStep).map { keptIndices[$0] }

        var meanDists = [Double](repeating: 0.0, count: keptIndices.count)
        for (idxPos, i) in keptIndices.enumerated() {
            let p = points[i]
            var nearest = [Double](repeating: Double.infinity, count: k)
            for j in refIndices where j != i {
                let q = points[j]
                let d2 = (p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2])
                if d2 < nearest[k - 1] {
                    nearest[k - 1] = d2
                    nearest.sort()
                }
            }
            let finite = nearest.filter(\.isFinite)
            meanDists[idxPos] = finite.isEmpty ? 0.0 : finite.map(sqrt).reduce(0, +) / Double(finite.count)
        }

        let avgD = meanDists.reduce(0, +) / Double(meanDists.count)
        let varD = meanDists.reduce(0.0) { $0 + ($1 - avgD) * ($1 - avgD) } / Double(meanDists.count)
        let cutoff = avgD + 1.8 * sqrt(max(0, varD))

        var outPts: [[Double]] = []
        var outCols: [[UInt8]] = []
        for (idxPos, i) in keptIndices.enumerated() where meanDists[idxPos] <= cutoff {
            outPts.append(points[i])
            if hasColor { outCols.append(colors[i]) }
        }
        return outPts.count >= 9 ? (outPts, outCols) : (points, colors)
    }

    /// Reconstructs a leveled, spike-free, RGB-textured terrain mesh, invoking `onIteration`
    /// after the initial grid and after each edge-preserving bilateral smoothing pass.
    public func buildTerrainMesh(
        from rawPoints: [[Double]],
        colors rawColors: [[UInt8]] = [],
        meanGravity: SIMD3<Float>,
        quality: ReconstructionQuality,
        onIteration: ((Int, Int, TerrainMesh) -> Void)? = nil
    ) throws -> TerrainMesh {
        guard rawPoints.count >= 9 else {
            throw ReconstructionError.insufficientFrames(minimumRequired: 12)
        }

        // Stage 1: IMU gravity auto-leveling
        let rot = gravityAlignmentRotation(meanGravity: meanGravity)
        let leveledRaw: [[Double]] = rawPoints.map { p in
            let v = rot * SIMD3<Float>(Float(p[0]), Float(p[1]), Float(p[2]))
            return [Double(v.x), Double(v.y), Double(v.z)]
        }

        // Stage 2: MAD + SOR outlier rejection
        let (cleanPoints, cleanColors) = filterOutliers(points: leveledRaw, colors: rawColors)
        let hasColor = cleanColors.count == cleanPoints.count

        // Robust 2%-98% horizontal bounding box to prevent stray edge points stretching the grid
        let xs = cleanPoints.map { $0[0] }.sorted()
        let zs = cleanPoints.map { $0[2] }.sorted()
        let loIdx = min(xs.count - 1, max(0, Int(Double(xs.count) * 0.02)))
        let hiIdx = min(xs.count - 1, max(loIdx + 1, Int(Double(xs.count) * 0.98)))
        let minX = xs[loIdx], maxX = xs[hiIdx]
        let minZ = zs[loIdx], maxZ = zs[hiIdx]
        let spanX = max(maxX - minX, 0.15)
        let spanZ = max(maxZ - minZ, 0.15)

        let gridRes: Int
        switch quality {
        case .preview: gridRes = 28
        case .standard: gridRes = 48
        case .high: gridRes = 72
        }

        let stepX = spanX / Double(gridRes - 1)
        let stepZ = spanZ / Double(gridRes - 1)
        let searchRadius2 = pow(max(stepX, stepZ) * 2.8, 2)

        var heights = [Double](repeating: 0.0, count: gridRes * gridRes)
        var validMask = [Bool](repeating: false, count: gridRes * gridRes)
        var gridColors = [[UInt8]](repeating: [148, 152, 146], count: gridRes * gridRes)

        for r in 0..<gridRes {
            let gz = minZ + Double(r) * stepZ
            for c in 0..<gridRes {
                let gx = minX + Double(c) * stepX
                var wSum = 0.0
                var ySum = 0.0
                var rSum = 0.0, gSum = 0.0, bSum = 0.0

                for i in cleanPoints.indices {
                    let p = cleanPoints[i]
                    let dx = p[0] - gx
                    let dz = p[2] - gz
                    let d2 = dx * dx + dz * dz
                    if d2 <= searchRadius2 {
                        // Gaussian spatial kernel prevents single-point IDW craters/spikes
                        let w = exp(-d2 / (0.45 * searchRadius2))
                        wSum += w
                        ySum += w * p[1]
                        if hasColor {
                            let col = cleanColors[i]
                            rSum += w * Double(col[0])
                            gSum += w * Double(col[1])
                            bSum += w * Double(col[2])
                        }
                    }
                }
                let cellIdx = r * gridRes + c
                if wSum > 1e-4 {
                    heights[cellIdx] = ySum / wSum
                    validMask[cellIdx] = true
                    if hasColor {
                        gridColors[cellIdx] = [
                            UInt8(clamping: Int((rSum / wSum).rounded())),
                            UInt8(clamping: Int((gSum / wSum).rounded())),
                            UInt8(clamping: Int((bSum / wSum).rounded()))
                        ]
                    }
                }
            }
        }

        // Fill isolated 1-cell holes smoothly from valid 4-neighbors
        for r in 1..<(gridRes - 1) {
            for c in 1..<(gridRes - 1) {
                let idx = r * gridRes + c
                guard !validMask[idx] else { continue }
                let neighbors = [idx - 1, idx + 1, idx - gridRes, idx + gridRes].filter { validMask[$0] }
                if neighbors.count >= 3 {
                    heights[idx] = neighbors.map { heights[$0] }.reduce(0, +) / Double(neighbors.count)
                    validMask[idx] = true
                    let avgR = neighbors.map { Int(gridColors[$0][0]) }.reduce(0, +) / neighbors.count
                    let avgG = neighbors.map { Int(gridColors[$0][1]) }.reduce(0, +) / neighbors.count
                    let avgB = neighbors.map { Int(gridColors[$0][2]) }.reduce(0, +) / neighbors.count
                    gridColors[idx] = [UInt8(avgR), UInt8(avgG), UInt8(avgB)]
                }
            }
        }

        // Build triangle topology once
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
            throw ReconstructionError.sessionFailed("有效点云覆盖过稀疏，请缓步多扫几圈后重试。")
        }

        func assembleMesh(_ hArray: [Double]) -> TerrainMesh {
            var verts: [[Double]] = []
            verts.reserveCapacity(gridRes * gridRes)
            for r in 0..<gridRes {
                let gz = minZ + Double(r) * stepZ
                for c in 0..<gridRes {
                    let gx = minX + Double(c) * stepX
                    verts.append([gx, hArray[r * gridRes + c], gz])
                }
            }
            return TerrainMesh(
                vertices: verts,
                triangles: triangles,
                vertexColors: gridColors,
                gridWidth: gridRes,
                gridHeight: gridRes
            )
        }

        // Stage 4: 4-pass edge-preserving bilateral heightfield smoothing (flattens planes, preserves real ridges)
        let totalPasses = 4
        let sigmaRange = 0.14 // 14cm range kernel preserves true ledges/slopes while flattening noise
        var currentH = heights
        onIteration?(0, totalPasses, assembleMesh(currentH))

        for pass in 1...totalPasses {
            var nextH = currentH
            for r in 1..<(gridRes - 1) {
                for c in 1..<(gridRes - 1) {
                    let centerIdx = r * gridRes + c
                    guard validMask[centerIdx] else { continue }
                    let hc = currentH[centerIdx]
                    var wSum = 1.0
                    var valSum = hc

                    for dr in -1...1 {
                        for dc in -1...1 where !(dr == 0 && dc == 0) {
                            let nIdx = (r + dr) * gridRes + (c + dc)
                            guard validMask[nIdx] else { continue }
                            let hn = currentH[nIdx]
                            let spatialW = (dr == 0 || dc == 0) ? 0.75 : 0.45
                            let dh = hn - hc
                            let rangeW = exp(-(dh * dh) / (2.0 * sigmaRange * sigmaRange))
                            let w = spatialW * rangeW
                            wSum += w
                            valSum += w * hn
                        }
                    }
                    nextH[centerIdx] = valSum / wSum
                }
            }
            currentH = nextH
            onIteration?(pass, totalPasses, assembleMesh(currentH))
        }

        return assembleMesh(currentH)
    }

    public func writeMesh(_ mesh: TerrainMesh, plyURL: URL, objURL: URL) throws {
        try meshIO.writePLY(mesh, to: plyURL)
        try meshIO.writeOBJ(mesh, to: objURL)
    }
}

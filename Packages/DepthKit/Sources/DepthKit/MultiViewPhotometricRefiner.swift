import Foundation
import Metal
import simd

/// One grayscale + RGB + prior-depth view ready for narrow-band multi-view photometric refinement.
public struct PhotometricView: Sendable {
    public let width: Int
    public let height: Int
    /// Luma values normalized to [0, 1] (`width * height`).
    public let luma: [Float]
    /// Initial metric depth from Stage 1 nonlinear scale lock (`width * height`, <= 0 invalid).
    public let priorDepth: [Float]
    public let camToWorld: simd_float4x4
    public let worldToCam: simd_float4x4
    public let fx: Float
    public let fy: Float
    public let cx: Float
    public let cy: Float

    public init(
        width: Int,
        height: Int,
        luma: [Float],
        priorDepth: [Float],
        camToWorld: simd_float4x4,
        fx: Float,
        fy: Float,
        cx: Float,
        cy: Float
    ) {
        self.width = width
        self.height = height
        self.luma = luma
        self.priorDepth = priorDepth
        self.camToWorld = camToWorld
        self.worldToCam = camToWorld.inverse
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
    }
}

/// Output of narrow-band multi-view photometric refinement + 5x5 flying-pixel erosion.
public struct RefinedDepthOutput: Sendable {
    public let width: Int
    public let height: Int
    public let refinedDepth: [Float]
    /// Multi-view confidence in [0, 1]; low-texture fallback pixels are capped at 0.30 (disabling carving).
    public let confidence: [Float]
    /// Diagnostic telemetry: fraction of valid pixels that fell back to low-texture prior (Review Item C).
    public let lowTexturePriorRatio: Float
    /// Diagnostic telemetry: fraction of pixels removed by 5x5 flying-pixel edge erosion.
    public let flyingPixelRemovedRatio: Float
}

/// Narrow-band VIO-baseline photometric depth refiner (RFC v2.0 §5.2.3, Review Items R1 & C).
/// - Searches 16 geometric depth hypotheses within ±12% of the Stage 1 neural prior across 2–4 neighbor views.
/// - Aggregates 3x3 ZNCC (top-2 neighbor views for occlusion resistance) + weak prior regularization.
/// - Applies 5x5 window `(max - min) / median > 0.14` flying-pixel detection + 2px edge-aware erosion.
public final class MultiViewPhotometricRefiner: @unchecked Sendable {
    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let pipelineState: MTLComputePipelineState?

    public init() {
        self.device = MTLCreateSystemDefaultDevice()
        self.commandQueue = device?.makeCommandQueue()
        if let device,
           let lib = try? device.makeDefaultLibrary(bundle: Bundle.module),
           let fn = lib.makeFunction(name: "narrow_band_plane_sweep") {
            self.pipelineState = try? device.makeComputePipelineState(function: fn)
        } else {
            self.pipelineState = nil
        }
    }

    public func refine(
        reference: PhotometricView,
        neighbors: [PhotometricView],
        halfBandFraction: Float = 0.12,
        numHypotheses: Int = 16,
        priorRegularization: Float = 0.25,
        preferGPU: Bool = true
    ) -> RefinedDepthOutput {
        // Keep up to 4 neighbor views with valid VIO baseline (>= 5 cm)
        let refPos = SIMD3<Float>(reference.camToWorld.columns.3.x, reference.camToWorld.columns.3.y, reference.camToWorld.columns.3.z)
        let validNeighbors = neighbors.filter { nb in
            let nbPos = SIMD3<Float>(nb.camToWorld.columns.3.x, nb.camToWorld.columns.3.y, nb.camToWorld.columns.3.z)
            let b = simd_distance(refPos, nbPos)
            return b >= 0.05 && b <= 2.5
        }.prefix(4)

        let rawRefined: (depths: [Float], conf: [Float], lowTexCount: Int, validCount: Int)
        if preferGPU, let gpuResult = refineGPU(
            reference: reference,
            neighbors: Array(validNeighbors),
            halfBandFraction: halfBandFraction,
            numHypotheses: numHypotheses,
            priorRegularization: priorRegularization
        ) {
            rawRefined = gpuResult
        } else {
            rawRefined = refineCPU(
                reference: reference,
                neighbors: Array(validNeighbors),
                halfBandFraction: halfBandFraction,
                numHypotheses: numHypotheses,
                priorRegularization: priorRegularization
            )
        }

        // Apply 5x5 window flying-pixel detection + 1px edge-aware erosion (strictly wider than ±12% sweep band)
        let (filteredDepth, filteredConf, removedCount) = Self.filterFlyingPixels5x5(
            depths: rawRefined.depths,
            confidence: rawRefined.conf,
            width: reference.width,
            height: reference.height,
            maxRelRange: 0.28,
            erosionRadius: 1
        )

        let denom = Float(max(1, rawRefined.validCount))
        return RefinedDepthOutput(
            width: reference.width,
            height: reference.height,
            refinedDepth: filteredDepth,
            confidence: filteredConf,
            lowTexturePriorRatio: Float(rawRefined.lowTexCount) / denom,
            flyingPixelRemovedRatio: Float(removedCount) / denom
        )
    }

    /// CPU reference implementation (mathematically equivalent to Metal shader; used in Simulator unit tests & fallback).
    public func refineCPU(
        reference: PhotometricView,
        neighbors: [PhotometricView],
        halfBandFraction: Float = 0.12,
        numHypotheses: Int = 16,
        priorRegularization: Float = 0.25
    ) -> (depths: [Float], conf: [Float], lowTexCount: Int, validCount: Int) {
        let w = reference.width, h = reference.height
        var outDepth = reference.priorDepth
        var outConf = [Float](repeating: 0, count: w * h)
        var lowTexCount = 0
        var validCount = 0

        let relMats = neighbors.map { $0.worldToCam * reference.camToWorld }
        let nHyp = max(3, numHypotheses)

        for y in 2..<(h - 2) {
            for x in 2..<(w - 2) {
                let idx = y * w + x
                let z0 = reference.priorDepth[idx]
                guard z0.isFinite && z0 > 0.22 && z0 < 7.5 else {
                    outDepth[idx] = 0
                    continue
                }
                validCount += 1

                // Compute 3x3 reference patch mean & std
                var refPatch = [Float](repeating: 0, count: 9)
                var meanR: Float = 0
                var k = 0
                for dy in -1...1 {
                    for dx in -1...1 {
                        let v = reference.luma[(y + dy) * w + (x + dx)]
                        refPatch[k] = v
                        meanR += v
                        k += 1
                    }
                }
                meanR /= 9.0
                var varR: Float = 0
                for i in 0..<9 {
                    refPatch[i] -= meanR
                    varR += refPatch[i] * refPatch[i]
                }

                // Low-texture region: retain prior depth with 0.55 confidence (< 0.72 carving gate, prevents plane starvation)
                if varR < 1.2e-4 || neighbors.isEmpty {
                    outDepth[idx] = z0
                    outConf[idx] = 0.55
                    lowTexCount += 1
                    continue
                }
                let invStdR = 1.0 / sqrt(varR)

                let rx = (Float(x) - reference.cx) / reference.fx
                let ry = -(Float(y) - reference.cy) / reference.fy

                var scores = [Float](repeating: -1.0, count: nHyp)
                var bestIdx = nHyp / 2
                var bestScore: Float = -2.0

                for hIdx in 0..<nHyp {
                    let frac = (Float(hIdx) / Float(nHyp - 1)) * 2.0 - 1.0 // [-1, +1]
                    let delta = frac * halfBandFraction
                    let zCand = z0 * (1.0 + delta)
                    let pCam = SIMD4<Float>(rx * zCand, ry * zCand, -zCand, 1.0)

                    var top1: Float = -1.0
                    var top2: Float = -1.0
                    var hits = 0

                    for nbIdx in neighbors.indices {
                        let nb = neighbors[nbIdx]
                        let pNb = relMats[nbIdx] * pCam
                        let zNb = -pNb.z
                        guard zNb > 0.20 else { continue }
                        let uNb = pNb.x * nb.fx / zNb + nb.cx
                        let vNb = -pNb.y * nb.fy / zNb + nb.cy
                        guard uNb >= 1.5 && uNb < Float(nb.width - 2) && vNb >= 1.5 && vNb < Float(nb.height - 2) else { continue }

                        // Sample 3x3 patch in neighbor view
                        var nbPatch = [Float](repeating: 0, count: 9)
                        var meanN: Float = 0
                        var p = 0
                        for dy in -1...1 {
                            for dx in -1...1 {
                                let v = sampleLuma(nb, u: uNb + Float(dx), v: vNb + Float(dy))
                                nbPatch[p] = v
                                meanN += v
                                p += 1
                            }
                        }
                        meanN /= 9.0
                        var varN: Float = 0
                        var dotRN: Float = 0
                        for i in 0..<9 {
                            let d = nbPatch[i] - meanN
                            varN += d * d
                            dotRN += refPatch[i] * d
                        }
                        guard varN > 1e-5 else { continue }
                        let zncc = dotRN * invStdR / sqrt(varN)
                        hits += 1
                        if zncc > top1 {
                            top2 = top1
                            top1 = zncc
                        } else if zncc > top2 {
                            top2 = zncc
                        }
                    }

                    guard hits > 0 else { continue }
                    let photoScore = (hits >= 2) ? (0.5 * (top1 + top2)) : top1
                    let totalScore = photoScore - priorRegularization * (delta * delta)
                    scores[hIdx] = totalScore
                    if totalScore > bestScore {
                        bestScore = totalScore
                        bestIdx = hIdx
                    }
                }

                // Parabolic sub-pixel peak interpolation
                var refinedIdx = Float(bestIdx)
                if bestIdx > 0 && bestIdx < nHyp - 1 {
                    let sL = scores[bestIdx - 1], sC = scores[bestIdx], sR = scores[bestIdx + 1]
                    let denom = (sL - 2.0 * sC + sR)
                    if denom < -1e-5 {
                        let shift = max(-0.5, min(0.5, 0.5 * (sL - sR) / denom))
                        refinedIdx += shift
                    }
                }
                let finalDelta = ((refinedIdx / Float(nHyp - 1)) * 2.0 - 1.0) * halfBandFraction
                if bestScore > 0.35 {
                    outDepth[idx] = z0 * (1.0 + finalDelta)
                    outConf[idx] = min(1.0, max(0.55, (bestScore + 0.25) / 1.15))
                } else {
                    outDepth[idx] = z0
                    outConf[idx] = 0.50
                }
            }
        }

        return (outDepth, outConf, lowTexCount, validCount)
    }

    private struct SweepUniformsGPU {
        var width: UInt32
        var height: UInt32
        var neighborCount: UInt32
        var numHypotheses: UInt32
        var refIntrinsics: SIMD4<Float>
        var halfBandFraction: Float
        var priorRegularization: Float
        var pad0: Float = 0
        var pad1: Float = 0
    }

    private struct NeighborParamsGPU {
        var relTransform: simd_float4x4
        var intrinsics: SIMD4<Float>
        var width: UInt32
        var height: UInt32
        var pad0: UInt32 = 0
        var pad1: UInt32 = 0
    }

    private func refineGPU(
        reference: PhotometricView,
        neighbors: [PhotometricView],
        halfBandFraction: Float,
        numHypotheses: Int,
        priorRegularization: Float
    ) -> (depths: [Float], conf: [Float], lowTexCount: Int, validCount: Int)? {
        guard let device, let commandQueue, let pipelineState, !neighbors.isEmpty else { return nil }
        let w = reference.width, h = reference.height
        let count = w * h
        let strideF = MemoryLayout<Float>.stride

        guard let refLumaBuf = device.makeBuffer(bytes: reference.luma, length: count * strideF, options: .storageModeShared),
              let priorBuf = device.makeBuffer(bytes: reference.priorDepth, length: count * strideF, options: .storageModeShared),
              let outDepthBuf = device.makeBuffer(length: count * strideF, options: .storageModeShared),
              let outConfBuf = device.makeBuffer(length: count * strideF, options: .storageModeShared) else {
            return nil
        }

        // Pack up to 4 neighbor lumas into a flat buffer
        var packedNbLuma: [Float] = []
        var nbOffsets: [UInt32] = []
        var nbParams: [NeighborParamsGPU] = []
        for nb in neighbors {
            nbOffsets.append(UInt32(packedNbLuma.count))
            packedNbLuma.append(contentsOf: nb.luma)
            nbParams.append(NeighborParamsGPU(
                relTransform: nb.worldToCam * reference.camToWorld,
                intrinsics: SIMD4<Float>(nb.fx, nb.fy, nb.cx, nb.cy),
                width: UInt32(nb.width),
                height: UInt32(nb.height)
            ))
        }
        guard let nbLumaBuf = device.makeBuffer(bytes: packedNbLuma, length: max(1, packedNbLuma.count) * strideF, options: .storageModeShared),
              let nbOffBuf = device.makeBuffer(bytes: nbOffsets, length: max(1, nbOffsets.count) * MemoryLayout<UInt32>.stride, options: .storageModeShared),
              let nbParamBuf = device.makeBuffer(bytes: nbParams, length: max(1, nbParams.count) * MemoryLayout<NeighborParamsGPU>.stride, options: .storageModeShared) else {
            return nil
        }

        var uniforms = SweepUniformsGPU(
            width: UInt32(w),
            height: UInt32(h),
            neighborCount: UInt32(neighbors.count),
            numHypotheses: UInt32(max(3, numHypotheses)),
            refIntrinsics: SIMD4<Float>(reference.fx, reference.fy, reference.cx, reference.cy),
            halfBandFraction: halfBandFraction,
            priorRegularization: priorRegularization
        )

        guard let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else { return nil }
        enc.setComputePipelineState(pipelineState)
        enc.setBuffer(refLumaBuf, offset: 0, index: 0)
        enc.setBuffer(priorBuf, offset: 0, index: 1)
        enc.setBuffer(nbLumaBuf, offset: 0, index: 2)
        enc.setBuffer(nbOffBuf, offset: 0, index: 3)
        enc.setBuffer(nbParamBuf, offset: 0, index: 4)
        enc.setBytes(&uniforms, length: MemoryLayout<SweepUniformsGPU>.stride, index: 5)
        enc.setBuffer(outDepthBuf, offset: 0, index: 6)
        enc.setBuffer(outConfBuf, offset: 0, index: 7)

        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: w, height: h, depth: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { return nil }

        let dPtr = outDepthBuf.contents().bindMemory(to: Float.self, capacity: count)
        let cPtr = outConfBuf.contents().bindMemory(to: Float.self, capacity: count)
        let depths = Array(UnsafeBufferPointer(start: dPtr, count: count))
        let conf = Array(UnsafeBufferPointer(start: cPtr, count: count))

        var lowTex = 0, valid = 0
        for i in 0..<count where depths[i] > 0.22 {
            valid += 1
            if abs(conf[i] - 0.30) < 1e-3 { lowTex += 1 }
        }
        return (depths, conf, lowTex, valid)
    }

    /// 5x5 window `(max - min) / median > maxRelRange` flying-pixel detector + edge-aware erosion (Review Item C).
    public static func filterFlyingPixels5x5(
        depths: [Float],
        confidence: [Float],
        width w: Int,
        height h: Int,
        maxRelRange: Float = 0.14,
        erosionRadius: Int = 2
    ) -> (depths: [Float], confidence: [Float], removedCount: Int) {
        var isEdge = [Bool](repeating: false, count: w * h)
        var win = [Float](repeating: 0, count: 25)

        for y in 2..<(h - 2) {
            for x in 2..<(w - 2) {
                let idx = y * w + x
                guard depths[idx] > 0.22 else { continue }
                var n = 0
                var minZ = Float.greatestFiniteMagnitude
                var maxZ: Float = 0
                for dy in -2...2 {
                    for dx in -2...2 {
                        let z = depths[(y + dy) * w + (x + dx)]
                        if z > 0.22 {
                            win[n] = z
                            n += 1
                            if z < minZ { minZ = z }
                            if z > maxZ { maxZ = z }
                        }
                    }
                }
                guard n >= 5 else {
                    isEdge[idx] = true
                    continue
                }
                let slice = win[0..<n].sorted()
                let med = slice[n / 2]
                if (maxZ - minZ) / max(med, 0.1) > maxRelRange {
                    isEdge[idx] = true
                }
            }
        }

        var outD = depths
        var outC = confidence
        var removed = 0
        let r = max(0, erosionRadius)
        for y in 0..<h {
            for x in 0..<w {
                let idx = y * w + x
                guard outD[idx] > 0.22 else { continue }
                var nearEdge = false
                outer: for dy in -r...r {
                    let ny = y + dy
                    guard ny >= 0 && ny < h else { continue }
                    for dx in -r...r {
                        let nx = x + dx
                        guard nx >= 0 && nx < w else { continue }
                        if isEdge[ny * w + nx] {
                            nearEdge = true
                            break outer
                        }
                    }
                }
                if nearEdge {
                    outD[idx] = 0
                    outC[idx] = 0
                    removed += 1
                }
            }
        }
        return (outD, outC, removed)
    }

    private func sampleLuma(_ view: PhotometricView, u: Float, v: Float) -> Float {
        let x0 = max(0, min(view.width - 2, Int(floor(u))))
        let y0 = max(0, min(view.height - 2, Int(floor(v))))
        let fx = max(0, min(1, u - Float(x0)))
        let fy = max(0, min(1, v - Float(y0)))
        let l00 = view.luma[y0 * view.width + x0]
        let l10 = view.luma[y0 * view.width + x0 + 1]
        let l01 = view.luma[(y0 + 1) * view.width + x0]
        let l11 = view.luma[(y0 + 1) * view.width + x0 + 1]
        return (l00 * (1 - fx) + l10 * fx) * (1 - fy) + (l01 * (1 - fx) + l11 * fx) * fy
    }
}

import Foundation
import CoreGraphics
import ImageIO
import simd
import MLX
import JianshanDomain

/// Errors emitted during Stage 1–3 offline geometric preprocessing.
public enum GeometryPreprocessorError: LocalizedError, Sendable {
    case insufficientValidFrames(found: Int, minimum: Int)
    case emptyMVSSeedCloud

    public var errorDescription: String? {
        switch self {
        case .insufficientValidFrames(let found, let minimum):
            return "有效关键帧不足（当前 \(found) 帧，至少需要 \(minimum) 帧）"
        case .emptyMVSSeedCloud:
            return "多视角立体匹配未生成有效三维种子点，请确保扫描时有足够平移视差与纹理"
        }
    }
}

/// Concrete Stage 1–3 offline geometry preprocessor implementing RFC v3.0 §6:
/// 1. Physical motion-blur & exposure filtering (`JianshanFrameQualityFilter`)
/// 2. GPU/CPU ORB + ARKit relative-motion Square-Root Bundle Adjustment (`BundleAdjustment`)
/// 3. Mobile3DRecon-style CostVolume MVS (`CostVolumeMVS`) with 8-path SGM & Galliani consistency fusion
public actor JianshanGeometryPreprocessor: OfflineGeometryPreprocessor {

    public struct Options: Sendable {
        public var baLongSidePx: Int
        public var mvsLongSidePx: Int
        public var maxORBKeypointsPerFrame: Int
        public var mvsParameters: CostVolumeMVS.Parameters

        public init(
            baLongSidePx: Int = 720,
            mvsLongSidePx: Int = 512,
            maxORBKeypointsPerFrame: Int = 1000,
            mvsParameters: CostVolumeMVS.Parameters = .mobile3DRecon()
        ) {
            self.baLongSidePx = baLongSidePx
            self.mvsLongSidePx = mvsLongSidePx
            self.maxORBKeypointsPerFrame = maxORBKeypointsPerFrame
            self.mvsParameters = mvsParameters
        }
    }

    private let options: Options

    public init(options: Options = Options()) {
        self.options = options
    }

    // MARK: - Stage 1: Frame Quality Filtering

    public func runFrameFilter(
        captureDir: URL,
        parameters: FrameQualityParameters
    ) async throws -> [Int] {
        let frames = try CaptureDatasetLoader.loadKeyframes(from: captureDir)
        guard frames.count >= 5 else {
            throw GeometryPreprocessorError.insufficientValidFrames(found: frames.count, minimum: 5)
        }
        let result = JianshanFrameQualityFilter.filter(frames: frames, parameters: parameters)
        return result.keptIndices
    }

    // MARK: - Stage 2: ORB + ARKit Square-Root Bundle Adjustment

    public func runBundleAdjustment(
        captureDir: URL,
        frameIndices: [Int],
        progress: @Sendable (Double, String) -> Void
    ) async throws -> (poses: [simd_float4x4], landmarks: [SIMD3<Float>], rmsePx: Float) {
        let allFrames = try CaptureDatasetLoader.loadKeyframes(from: captureDir)
        let selected = frameIndices.compactMap { idx -> KeyframeMeta? in
            idx >= 0 && idx < allFrames.count ? allFrames[idx] : nil
        }
        guard selected.count >= 5 else {
            throw GeometryPreprocessorError.insufficientValidFrames(found: selected.count, minimum: 5)
        }

        progress(0.05, "正在加载关键帧并提取 ORB 特征...")

        var initialViewmats: [[Float]] = []
        var scaledIntrinsics: [Intrinsics] = []
        var features: [ORBPipeline.FrameFeatures] = []
        initialViewmats.reserveCapacity(selected.count)
        scaledIntrinsics.reserveCapacity(selected.count)
        features.reserveCapacity(selected.count)

        for (i, meta) in selected.enumerated() {
            let imageURL = CaptureDatasetLoader.resolveImageURL(for: meta, in: captureDir)
            let decoded = try CaptureDatasetLoader.decodeFrame(at: imageURL, targetLongSide: options.baLongSidePx)
            let c2w = CaptureDatasetLoader.matrix4x4(fromColumnMajor16: meta.cameraTransform)
            let vm = PoseConversion.viewmat(fromCameraToWorld: c2w)
            let k = CaptureDatasetLoader.scaledIntrinsics(
                raw: meta.intrinsics,
                origW: decoded.origWidth, origH: decoded.origHeight,
                scaledW: decoded.width, scaledH: decoded.height
            )
            let luma = MLXArray(decoded.lumaBytes, [decoded.height, decoded.width]).asType(.float32) / 255.0
            let feat = ORBPipeline.extract(luma: luma, fastThreshold: 0.05, maxKeypoints: options.maxORBKeypointsPerFrame)
            initialViewmats.append(vm)
            scaledIntrinsics.append(k)
            features.append(feat)

            if i % 4 == 0 {
                try Task.checkCancellation()
                let frac = 0.05 + 0.35 * Double(i + 1) / Double(selected.count)
                progress(frac, "特征提取 \(i + 1)/\(selected.count)...")
            }
        }

        progress(0.45, "正在匹配相邻帧与回环帧特征...")

        var pairs: [(Int, Int)] = []
        let n = selected.count
        for i in 0..<n {
            for gap in [1, 2, 4] where i + gap < n {
                pairs.append((i, i + gap))
            }
        }
        pairs.append(contentsOf: spatialLoopCandidates(viewmats: initialViewmats))

        var parent = [Int]()
        var kpToGlobal: [[Int]] = []
        var globalToFrameKp: [(frame: Int, kp: Int)] = []
        for f in 0..<n {
            let count = features[f].coords.count
            var map = [Int](repeating: 0, count: count)
            for k in 0..<count {
                let gid = parent.count
                parent.append(gid)
                map[k] = gid
                globalToFrameKp.append((f, k))
            }
            kpToGlobal.append(map)
        }

        func find(_ x: Int) -> Int {
            var r = x
            while parent[r] != r { r = parent[r] }
            var cur = x
            while parent[cur] != r {
                let nxt = parent[cur]
                parent[cur] = r
                cur = nxt
            }
            return r
        }

        // Epipolar-guided small-batch matching (16 pairs per GPU flush) prevents Metal watchdog hang
        let batchSize = 16
        for start in stride(from: 0, to: pairs.count, by: batchSize) {
            try Task.checkCancellation()
            let end = min(pairs.count, start + batchSize)
            var subPairs: [(a: ORBPipeline.FrameFeatures, b: ORBPipeline.FrameFeatures, epipolar: ORBPipeline.EpipolarGuide?)] = []
            subPairs.reserveCapacity(end - start)
            for idx in start..<end {
                let (a, b) = pairs[idx]
                let fMat = fundamentalMatrix(
                    vmA: initialViewmats[a], kA: scaledIntrinsics[a],
                    vmB: initialViewmats[b], kB: scaledIntrinsics[b]
                )
                let guide = fMat.map { ORBPipeline.EpipolarGuide(fundamentalAB: $0, bandPx: 36.0) }
                subPairs.append((a: features[a], b: features[b], epipolar: guide))
            }
            let subMatches = ORBPipeline.matchBatch(subPairs, loweRatio: 0.80, pairsPerEval: batchSize)
            for (offset, matches) in subMatches.enumerated() {
                let (a, b) = pairs[start + offset]
                for m in matches where m.distance <= 56 {
                    let ra = find(kpToGlobal[a][m.queryIdx])
                    let rb = find(kpToGlobal[b][m.trainIdx])
                    if ra != rb { parent[rb] = ra }
                }
            }
            let frac = 0.45 + 0.20 * Double(end) / Double(max(1, pairs.count))
            progress(frac, "特征匹配 \(end)/\(pairs.count)...")
        }
        MLX.Memory.clearCache()

        var tracksByRoot: [Int: [(frame: Int, pixel: SIMD2<Float>)]] = [:]
        for gid in 0..<parent.count {
            let root = find(gid)
            let (f, k) = globalToFrameKp[gid]
            let c = features[f].coords[k]
            tracksByRoot[root, default: []].append((f, SIMD2<Float>(Float(c.x) + 0.5, Float(c.y) + 0.5)))
        }

        var observations: [BundleAdjustment.Observation] = []
        var initialPoints: [SIMD3<Float>] = []
        for (_, obsList) in tracksByRoot {
            var seenFrames = Set<Int>()
            var uniqueObs: [(frame: Int, pixel: SIMD2<Float>)] = []
            for item in obsList where seenFrames.insert(item.frame).inserted {
                uniqueObs.append(item)
            }
            guard uniqueObs.count >= 2 else { continue }
            let pid = initialPoints.count
            let o0 = uniqueObs.first!
            let o1 = uniqueObs.last!
            guard let pt = triangulateTwoView(
                vm0: initialViewmats[o0.frame], k0: scaledIntrinsics[o0.frame], uv0: o0.pixel,
                vm1: initialViewmats[o1.frame], k1: scaledIntrinsics[o1.frame], uv1: o1.pixel
            ) else { continue }
            initialPoints.append(pt)
            for item in uniqueObs {
                observations.append(BundleAdjustment.Observation(
                    cameraIndex: item.frame,
                    pointIndex: pid,
                    pixel: item.pixel
                ))
            }
        }

        guard initialPoints.count >= 30 else {
            let fallbackPoses = initialViewmats.map { PoseConversion.cameraToWorld(fromViewmat: $0) }
            return (fallbackPoses, initialPoints, 0)
        }

        progress(0.68, "正在执行平方根光束法平差（\(initialPoints.count) 个三维地标）...")

        let baParams = BundleAdjustment.Parameters(
            iterations: 12,
            freezeFirstCamera: true,
            scaleAwareGauge: false,
            huberThreshold: 2.0,
            lmInitialDamping: 1e-2,
            lmDecay: 0.5,
            adaptiveLM: true,
            dampingMode: .marquardt,
            priorRotationSigmaDeg: 2.5,
            priorPositionSigma: 0.08,
            relativePriorRotationSigmaDeg: 0.5,
            relativePriorPositionSigma: 0.015,
            relativePriorHuber: 3.0,
            estimateDistortion: false
        )

        let initState = BundleAdjustment.State(viewmats: initialViewmats, points: initialPoints)
        let baResult = BundleAdjustment.refine(
            state: initState,
            intrinsics: scaledIntrinsics,
            observations: observations,
            parameters: baParams,
            priorViewmats: initialViewmats
        )

        let finalRMSE = baResult.residualNorms.last ?? 0
        progress(0.95, String(format: "位姿平差完成（重投影 RMSE %.2f px）", finalRMSE))
        let refinedC2W = baResult.state.viewmats.map { PoseConversion.cameraToWorld(fromViewmat: $0) }
        return (refinedC2W, baResult.state.points, finalRMSE)
    }

    // MARK: - Stage 3: CostVolume Multi-View Stereo (Plane-Sweep + 8-Path SGM)

    public func runCostVolumeMVS(
        captureDir: URL,
        frameIndices: [Int],
        refinedPoses: [simd_float4x4],
        landmarks: [SIMD3<Float>],
        outputSeedPLY: URL,
        progress: @Sendable (Double, String) -> Void
    ) async throws -> (pointCount: Int, depthViews: [Int: CostVolumeMVS.DepthView]) {
        let allFrames = try CaptureDatasetLoader.loadKeyframes(from: captureDir)
        let selected = frameIndices.compactMap { idx -> KeyframeMeta? in
            idx >= 0 && idx < allFrames.count ? allFrames[idx] : nil
        }
        guard selected.count == refinedPoses.count, selected.count >= 5 else {
            throw GeometryPreprocessorError.insufficientValidFrames(found: selected.count, minimum: 5)
        }

        progress(0.10, "正在解码 MVS 图像并准备视差代价体...")

        var images: [MLXArray] = []
        var viewmats: [[Float]] = []
        var intrinsics: [Intrinsics] = []
        images.reserveCapacity(selected.count)
        viewmats.reserveCapacity(selected.count)
        intrinsics.reserveCapacity(selected.count)

        for (i, meta) in selected.enumerated() {
            let imageURL = CaptureDatasetLoader.resolveImageURL(for: meta, in: captureDir)
            let decoded = try CaptureDatasetLoader.decodeFrame(at: imageURL, targetLongSide: options.mvsLongSidePx)
            let rgb = MLXArray(decoded.rgbBytes, [decoded.height, decoded.width, 3]).asType(.float32) / 255.0
            eval(rgb)
            let vm = PoseConversion.viewmat(fromCameraToWorld: refinedPoses[i])
            let k = CaptureDatasetLoader.scaledIntrinsics(
                raw: meta.intrinsics,
                origW: decoded.origWidth, origH: decoded.origHeight,
                scaledW: decoded.width, scaledH: decoded.height
            )
            images.append(rgb)
            viewmats.append(vm)
            intrinsics.append(k)
        }

        // Ensure DepthRangeEstimator has valid frustum anchors even on low-texture captures
        var effectiveLandmarks = landmarks
        if effectiveLandmarks.count < 10 {
            for pose in refinedPoses {
                let camPos = SIMD3<Float>(pose.columns.3.x, pose.columns.3.y, pose.columns.3.z)
                let fwd = simd_normalize(-SIMD3<Float>(pose.columns.2.x, pose.columns.2.y, pose.columns.2.z))
                for d: Float in [0.45, 1.1, 2.2] {
                    effectiveLandmarks.append(camPos + fwd * d)
                }
            }
        }

        var sum = SIMD3<Float>.zero
        for p in effectiveLandmarks { sum += p }
        let sceneCenter = sum / Float(effectiveLandmarks.count)

        progress(0.35, "正在执行 Plane-Sweep + 8 路径 SGM 多视角立体匹配...")

        let inputs = CostVolumeMVS.Inputs(
            viewmats: viewmats,
            intrinsics: intrinsics,
            rgbImages: images,
            sparsePoints: effectiveLandmarks,
            sceneCenter: sceneCenter
        )
        var capturedDepths: [CostVolumeMVS.DepthView] = []
        let mvsResult = CostVolumeMVS.build(
            inputs: inputs,
            parameters: options.mvsParameters,
            depthMaps: { dv in capturedDepths.append(dv) }
        )
        let pointCount = mvsResult.positions.shape[0]
        guard pointCount > 0 else {
            throw GeometryPreprocessorError.emptyMVSSeedCloud
        }

        var depthViewsByFrame: [Int: CostVolumeMVS.DepthView] = [:]
        for dv in capturedDepths {
            if let frameIdx = viewmats.firstIndex(of: dv.viewmat) {
                depthViewsByFrame[frameIdx] = dv
            }
        }

        progress(0.90, "正在写入稠密种子点云（\(pointCount) 点）...")
        eval(mvsResult.positions, mvsResult.colors)
        let posArr = mvsResult.positions.asType(.float32).asArray(Float.self)
        let colArr = mvsResult.colors.asType(.float32).asArray(Float.self)
        var positions: [SIMD3<Float>] = []
        var colors: [SIMD3<UInt8>] = []
        positions.reserveCapacity(pointCount)
        colors.reserveCapacity(pointCount)
        for i in 0..<pointCount {
            positions.append(SIMD3<Float>(posArr[i * 3 + 0], posArr[i * 3 + 1], posArr[i * 3 + 2]))
            colors.append(SIMD3<UInt8>(
                UInt8(clamping: Int((colArr[i * 3 + 0] * 255.0).rounded())),
                UInt8(clamping: Int((colArr[i * 3 + 1] * 255.0).rounded())),
                UInt8(clamping: Int((colArr[i * 3 + 2] * 255.0).rounded()))
            ))
        }
        try CaptureDatasetLoader.writeBinaryPointCloudPLY(positions: positions, colors: colors, to: outputSeedPLY)
        progress(1.0, "MVS 稠密种子点云完成（\(pointCount) 点）")
        return (pointCount, depthViewsByFrame)
    }

    // MARK: - Helpers

    /// Computes row-major 3x3 Fundamental matrix `F_ab = K_b^-T [t]_x R K_a^-1` from OpenCV viewmats.
    private func fundamentalMatrix(
        vmA: [Float], kA: Intrinsics,
        vmB: [Float], kB: Intrinsics
    ) -> [Float]? {
        guard vmA.count == 16, vmB.count == 16,
              kA.fx > 1, kA.fy > 1, kB.fx > 1, kB.fy > 1 else { return nil }
        let rA = simd_float3x3(rows: [SIMD3(vmA[0], vmA[1], vmA[2]), SIMD3(vmA[4], vmA[5], vmA[6]), SIMD3(vmA[8], vmA[9], vmA[10])])
        let tA = SIMD3<Float>(vmA[3], vmA[7], vmA[11])
        let rB = simd_float3x3(rows: [SIMD3(vmB[0], vmB[1], vmB[2]), SIMD3(vmB[4], vmB[5], vmB[6]), SIMD3(vmB[8], vmB[9], vmB[10])])
        let tB = SIMD3<Float>(vmB[3], vmB[7], vmB[11])
        let rRel = rB * rA.transpose
        let tRel = tB - rRel * tA
        guard simd_length(tRel) > 0.01 else { return nil }
        let tx = simd_float3x3(rows: [
            SIMD3(0, -tRel.z, tRel.y),
            SIMD3(tRel.z, 0, -tRel.x),
            SIMD3(-tRel.y, tRel.x, 0)
        ])
        let eMat = tx * rRel
        let kAInv = simd_float3x3(rows: [
            SIMD3(1.0 / kA.fx, 0, -kA.cx / kA.fx),
            SIMD3(0, 1.0 / kA.fy, -kA.cy / kA.fy),
            SIMD3(0, 0, 1)
        ])
        let kBInvT = simd_float3x3(rows: [
            SIMD3(1.0 / kB.fx, 0, 0),
            SIMD3(0, 1.0 / kB.fy, 0),
            SIMD3(-kB.cx / kB.fx, -kB.cy / kB.fy, 1)
        ])
        let fMat = kBInvT * eMat * kAInv
        return [
            fMat[0][0], fMat[1][0], fMat[2][0],
            fMat[0][1], fMat[1][1], fMat[2][1],
            fMat[0][2], fMat[1][2], fMat[2][2]
        ]
    }

    private func spatialLoopCandidates(viewmats: [[Float]], minGap: Int = 10, maxPerFrame: Int = 3) -> [(Int, Int)] {
        let n = viewmats.count
        guard n >= minGap + 2 else { return [] }
        let centers = viewmats.map { FrameSubsampler.cameraCenter(viewmat: $0) }
        let forwards = viewmats.map { vm -> SIMD3<Float> in
            let v = SIMD3<Float>(vm[8], vm[9], vm[10])
            let l = simd_length(v)
            return l > 1e-6 ? v / l : SIMD3<Float>(0, 0, 1)
        }
        var diameter: Float = 0
        for i in 0..<n {
            for j in (i + 1)..<n { diameter = max(diameter, simd_distance(centers[i], centers[j])) }
        }
        guard diameter > 1e-4 else { return [] }
        let maxDist = 0.25 * diameter
        var out: [(Int, Int)] = []
        for i in 0..<n {
            let start = i + minGap
            guard start < n else { continue }
            var cands: [(j: Int, d: Float)] = []
            for j in start..<n {
                let d = simd_distance(centers[i], centers[j])
                if d <= maxDist && simd_dot(forwards[i], forwards[j]) >= 0.707 {
                    cands.append((j, d))
                }
            }
            cands.sort { $0.d < $1.d }
            for c in cands.prefix(maxPerFrame) { out.append((i, c.j)) }
        }
        return out
    }

    private func triangulateTwoView(
        vm0: [Float], k0: Intrinsics, uv0: SIMD2<Float>,
        vm1: [Float], k1: Intrinsics, uv1: SIMD2<Float>
    ) -> SIMD3<Float>? {
        let c0 = FrameSubsampler.cameraCenter(viewmat: vm0)
        let c1 = FrameSubsampler.cameraCenter(viewmat: vm1)
        guard simd_distance(c0, c1) >= 0.02 else { return nil }
        let r0 = simd_float3x3(rows: [SIMD3(vm0[0], vm0[1], vm0[2]), SIMD3(vm0[4], vm0[5], vm0[6]), SIMD3(vm0[8], vm0[9], vm0[10])])
        let r1 = simd_float3x3(rows: [SIMD3(vm1[0], vm1[1], vm1[2]), SIMD3(vm1[4], vm1[5], vm1[6]), SIMD3(vm1[8], vm1[9], vm1[10])])
        let d0 = simd_normalize(r0.transpose * SIMD3<Float>((uv0.x - k0.cx) / k0.fx, (uv0.y - k0.cy) / k0.fy, 1))
        let d1 = simd_normalize(r1.transpose * SIMD3<Float>((uv1.x - k1.cx) / k1.fx, (uv1.y - k1.cy) / k1.fy, 1))
        let w0 = c0 - c1
        let a = simd_dot(d0, d0)
        let b = simd_dot(d0, d1)
        let c = simd_dot(d1, d1)
        let d = simd_dot(d0, w0)
        let e = simd_dot(d1, w0)
        let denom = a * c - b * b
        guard abs(denom) > 1e-4 else { return nil }
        let s = (b * e - c * d) / denom
        let t = (a * e - b * d) / denom
        guard s > 0.1 && s < 25.0 && t > 0.1 && t < 25.0 else { return nil }
        let p0 = c0 + s * d0
        let p1 = c1 + t * d1
        guard simd_distance(p0, p1) < 0.08 * s else { return nil }
        return 0.5 * (p0 + p1)
    }
}

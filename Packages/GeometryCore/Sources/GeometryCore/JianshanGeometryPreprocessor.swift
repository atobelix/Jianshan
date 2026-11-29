import Foundation
import CoreGraphics
import ImageIO
import simd
import MLX
import JianshanDomain

/// Errors emitted during Stage 1–3 offline geometric preprocessing.
public enum GeometryPreprocessorError: LocalizedError, Sendable {
    case missingManifest(URL)
    case insufficientValidFrames(found: Int, minimum: Int)
    case imageDecodeFailed(String)
    case emptyMVSSeedCloud

    public var errorDescription: String? {
        switch self {
        case .missingManifest(let url):
            return "未找到采集关键帧清单：\(url.lastPathComponent)"
        case .insufficientValidFrames(let found, let minimum):
            return "有效关键帧不足（当前 \(found) 帧，至少需要 \(minimum) 帧）"
        case .imageDecodeFailed(let name):
            return "无法解码关键帧图像：\(name)"
        case .emptyMVSSeedCloud:
            return "多视角立体匹配未生成有效三维种子点，请确保扫描时有足够平移视差与纹理"
        }
    }
}

/// Concrete Stage 1–3 offline geometry preprocessor implementing RFC v3.0 §6:
/// 1. Physical motion-blur & exposure filtering (`JianshanFrameQualityFilter`)
/// 2. GPU ORB + ARKit relative-motion Square-Root Bundle Adjustment (`BundleAdjustment`)
/// 3. Mobile3DRecon-style CostVolume MVS (`CostVolumeMVS`) with Galliani consistency fusion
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
        let frames = try loadKeyframeManifest(from: captureDir)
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
        let allFrames = try loadKeyframeManifest(from: captureDir)
        let selected = frameIndices.compactMap { idx -> KeyframeMeta? in
            idx >= 0 && idx < allFrames.count ? allFrames[idx] : nil
        }
        guard selected.count >= 5 else {
            throw GeometryPreprocessorError.insufficientValidFrames(found: selected.count, minimum: 5)
        }

        progress(0.05, "正在加载关键帧并提取 GPU ORB 特征...")

        var initialViewmats: [[Float]] = []
        var scaledIntrinsics: [Intrinsics] = []
        var features: [ORBPipeline.FrameFeatures] = []
        initialViewmats.reserveCapacity(selected.count)
        scaledIntrinsics.reserveCapacity(selected.count)
        features.reserveCapacity(selected.count)

        for (i, meta) in selected.enumerated() {
            let imageURL = resolveImageURL(for: meta, in: captureDir)
            let decoded = try decodeRGB(at: imageURL, targetLongSide: options.baLongSidePx)
            let c2w = matrix4x4(fromColumnMajor16: meta.cameraTransform)
            let vm = PoseConversion.viewmat(fromCameraToWorld: c2w)
            let rawK = parseIntrinsics(from: meta.intrinsics, width: decoded.origWidth, height: decoded.origHeight)
            let k = PoseConversion.scaledIntrinsics(
                fx: rawK.fx, fy: rawK.fy, cx: rawK.cx, cy: rawK.cy,
                originalWidth: decoded.origWidth, originalHeight: decoded.origHeight,
                scaledWidth: decoded.width, scaledHeight: decoded.height
            )
            let rgb = MLXArray(decoded.rgbBytes, [decoded.height, decoded.width, 3]).asType(.float32) / 255.0
            let luma = CensusTransform.rgbToLuma(rgb)
            let feat = ORBPipeline.extract(luma: luma, fastThreshold: 0.05, maxKeypoints: options.maxORBKeypointsPerFrame)
            initialViewmats.append(vm)
            scaledIntrinsics.append(k)
            features.append(feat)

            if i % 8 == 0 {
                let frac = 0.05 + 0.35 * Double(i + 1) / Double(selected.count)
                progress(frac, "提取特征 \(i + 1)/\(selected.count)...")
            }
        }

        progress(0.45, "正在匹配相邻帧与回环帧特征...")

        // Build candidate pairs: temporal neighbors (1, 2, 4) + spatial proximity loop closures.
        var pairs: [(Int, Int)] = []
        let n = selected.count
        for i in 0..<n {
            for gap in [1, 2, 4] where i + gap < n {
                pairs.append((i, i + gap))
            }
        }
        pairs.append(contentsOf: spatialLoopCandidates(viewmats: initialViewmats))

        // Match ORB features and assemble 2D-3D tracks via union-find.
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

        let batchPairs = pairs.map { (a: features[$0.0], b: features[$0.1], epipolar: nil as ORBPipeline.EpipolarGuide?) }
        let batchMatches = ORBPipeline.matchBatch(batchPairs, loweRatio: 0.80)
        for (pairIdx, matches) in batchMatches.enumerated() {
            let (a, b) = pairs[pairIdx]
            for m in matches where m.distance <= 56 {
                let ra = find(kpToGlobal[a][m.queryIdx])
                let rb = find(kpToGlobal[b][m.trainIdx])
                if ra != rb { parent[rb] = ra }
            }
        }

        // Group tracks seen in >= 2 distinct frames.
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
            // Triangulate initial 3D point from first and last view in the track.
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

        // If insufficient tracks (e.g. blank wall), safely return ARKit poses without corrupting trajectory.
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

    // MARK: - Stage 3: CostVolume Multi-View Stereo (Plane-Sweep + SIMD SGM)

    public func runCostVolumeMVS(
        captureDir: URL,
        frameIndices: [Int],
        refinedPoses: [simd_float4x4],
        landmarks: [SIMD3<Float>],
        outputSeedPLY: URL,
        progress: @Sendable (Double, String) -> Void
    ) async throws -> Int {
        let allFrames = try loadKeyframeManifest(from: captureDir)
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
            let imageURL = resolveImageURL(for: meta, in: captureDir)
            let decoded = try decodeRGB(at: imageURL, targetLongSide: options.mvsLongSidePx)
            let rgb = MLXArray(decoded.rgbBytes, [decoded.height, decoded.width, 3]).asType(.float32) / 255.0
            eval(rgb)
            let vm = PoseConversion.viewmat(fromCameraToWorld: refinedPoses[i])
            let rawK = parseIntrinsics(from: meta.intrinsics, width: decoded.origWidth, height: decoded.origHeight)
            let k = PoseConversion.scaledIntrinsics(
                fx: rawK.fx, fy: rawK.fy, cx: rawK.cx, cy: rawK.cy,
                originalWidth: decoded.origWidth, originalHeight: decoded.origHeight,
                scaledWidth: decoded.width, scaledHeight: decoded.height
            )
            images.append(rgb)
            viewmats.append(vm)
            intrinsics.append(k)
        }

        let sceneCenter: SIMD3<Float>
        if !landmarks.isEmpty {
            var sum = SIMD3<Float>.zero
            for p in landmarks { sum += p }
            sceneCenter = sum / Float(landmarks.count)
        } else {
            var sum = SIMD3<Float>.zero
            for vm in viewmats { sum += FrameSubsampler.cameraCenter(viewmat: vm) }
            sceneCenter = sum / Float(viewmats.count)
        }

        progress(0.35, "正在执行 Plane-Sweep + 8 路径 SIMD SGM 多视角立体匹配...")

        let inputs = CostVolumeMVS.Inputs(
            viewmats: viewmats,
            intrinsics: intrinsics,
            rgbImages: images,
            sparsePoints: landmarks,
            sceneCenter: sceneCenter
        )
        let mvsResult = CostVolumeMVS.build(inputs: inputs, parameters: options.mvsParameters)
        let pointCount = mvsResult.positions.shape[0]
        guard pointCount > 0 else {
            throw GeometryPreprocessorError.emptyMVSSeedCloud
        }

        progress(0.90, "正在写入稠密种子点云（\(pointCount) 点）...")
        try writeSeedPLY(positions: mvsResult.positions, colors: mvsResult.colors, to: outputSeedPLY)
        progress(1.0, "MVS 稠密种子点云完成（\(pointCount) 点）")
        return pointCount
    }

    // MARK: - Helpers

    private func loadKeyframeManifest(from captureDir: URL) throws -> [KeyframeMeta] {
        let candidates = [
            captureDir.appendingPathComponent("keyframes.json"),
            captureDir.appendingPathComponent("raw_capture/keyframes.json")
        ]
        for url in candidates where FileManager.default.fileExists(atPath: url.path) {
            let data = try Data(contentsOf: url)
            return try JSONDecoder().decode([KeyframeMeta].self, from: data)
        }
        throw GeometryPreprocessorError.missingManifest(candidates[0])
    }

    private func resolveImageURL(for meta: KeyframeMeta, in captureDir: URL) -> URL {
        let direct = captureDir.appendingPathComponent(meta.imageFilename)
        if FileManager.default.fileExists(atPath: direct.path) { return direct }
        let inImages = captureDir.appendingPathComponent("images").appendingPathComponent(meta.imageFilename)
        if FileManager.default.fileExists(atPath: inImages.path) { return inImages }
        return captureDir.appendingPathComponent("raw_capture/images").appendingPathComponent(meta.imageFilename)
    }

    private func decodeRGB(at url: URL, targetLongSide: Int) throws -> (rgbBytes: [UInt8], width: Int, height: Int, origWidth: Int, origHeight: Int) {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let origW = props[kCGImagePropertyPixelWidth] as? Int,
              let origH = props[kCGImagePropertyPixelHeight] as? Int else {
            throw GeometryPreprocessorError.imageDecodeFailed(url.lastPathComponent)
        }
        let thumbOpts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: max(64, targetLongSide)
        ]
        guard let cgImg = CGImageSourceCreateThumbnailAtIndex(src, 0, thumbOpts as CFDictionary) else {
            throw GeometryPreprocessorError.imageDecodeFailed(url.lastPathComponent)
        }
        let w = cgImg.width
        let h = cgImg.height
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ) else {
            throw GeometryPreprocessorError.imageDecodeFailed(url.lastPathComponent)
        }
        ctx.draw(cgImg, in: CGRect(x: 0, y: 0, width: w, height: h))
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) {
            rgb[i * 3 + 0] = rgba[i * 4 + 0]
            rgb[i * 3 + 1] = rgba[i * 4 + 1]
            rgb[i * 3 + 2] = rgba[i * 4 + 2]
        }
        return (rgb, w, h, origW, origH)
    }

    private func matrix4x4(fromColumnMajor16 arr: [Float]) -> simd_float4x4 {
        guard arr.count == 16 else { return matrix_identity_float4x4 }
        return simd_float4x4(
            SIMD4<Float>(arr[0], arr[1], arr[2], arr[3]),
            SIMD4<Float>(arr[4], arr[5], arr[6], arr[7]),
            SIMD4<Float>(arr[8], arr[9], arr[10], arr[11]),
            SIMD4<Float>(arr[12], arr[13], arr[14], arr[15])
        )
    }

    private func parseIntrinsics(from arr: [Float], width: Int, height: Int) -> Intrinsics {
        if arr.count == 9 && arr[0] > 10 && arr[4] > 10 {
            return (fx: arr[0], fy: arr[4], cx: arr[6], cy: arr[7])
        }
        let f = Float(max(width, height)) * 0.85
        return (fx: f, fy: f, cx: Float(width) * 0.5, cy: Float(height) * 0.5)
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

    private func writeSeedPLY(positions: MLXArray, colors: MLXArray, to url: URL) throws {
        eval(positions, colors)
        let n = positions.shape[0]
        let posArr = positions.asType(.float32).asArray(Float.self)
        let colArr = colors.asType(.float32).asArray(Float.self)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var data = Data()
        let header = """
        ply
        format binary_little_endian 1.0
        element vertex \(n)
        property float x
        property float y
        property float z
        property uchar red
        property uchar green
        property uchar blue
        end_header\n
        """
        data.append(contentsOf: header.utf8)
        data.reserveCapacity(data.count + n * 15)
        for i in 0..<n {
            var x = posArr[i * 3 + 0]
            var y = posArr[i * 3 + 1]
            var z = posArr[i * 3 + 2]
            withUnsafeBytes(of: &x) { data.append(contentsOf: $0) }
            withUnsafeBytes(of: &y) { data.append(contentsOf: $0) }
            withUnsafeBytes(of: &z) { data.append(contentsOf: $0) }
            let r = UInt8(clamping: Int((colArr[i * 3 + 0] * 255.0).rounded()))
            let g = UInt8(clamping: Int((colArr[i * 3 + 1] * 255.0).rounded()))
            let b = UInt8(clamping: Int((colArr[i * 3 + 2] * 255.0).rounded()))
            data.append(r)
            data.append(g)
            data.append(b)
        }
        try data.write(to: url, options: .atomic)
    }
}

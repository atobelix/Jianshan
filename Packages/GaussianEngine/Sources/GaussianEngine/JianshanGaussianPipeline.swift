import Foundation
import CoreGraphics
import ImageIO
import simd
import MLX
import JianshanDomain
import GeometryCore

/// Result emitted after on-device 3DGS training and GOF-TSDF mesh extraction.
public struct GaussianPipelineOutput: Sendable {
    public let spzURL: URL
    public let plyURL: URL
    public let meshOBJURL: URL?
    public let gaussianCount: Int
    public let iterationsCompleted: Int
    public let meshVertexCount: Int
    public let meshTriangleCount: Int

    public init(
        spzURL: URL,
        plyURL: URL,
        meshOBJURL: URL?,
        gaussianCount: Int,
        iterationsCompleted: Int,
        meshVertexCount: Int,
        meshTriangleCount: Int
    ) {
        self.spzURL = spzURL
        self.plyURL = plyURL
        self.meshOBJURL = meshOBJURL
        self.gaussianCount = gaussianCount
        self.iterationsCompleted = iterationsCompleted
        self.meshVertexCount = meshVertexCount
        self.meshTriangleCount = meshTriangleCount
    }
}

public enum GaussianPipelineError: LocalizedError, Sendable {
    case seedCloudEmpty
    case insufficientTrainingViews
    case imageDecodeFailed(String)

    public var errorDescription: String? {
        switch self {
        case .seedCloudEmpty:
            return "MVS 种子点云为空，无法初始化 3DGS 场景"
        case .insufficientTrainingViews:
            return "可用训练视角不足，请采集更多清晰关键帧"
        case .imageDecodeFailed(let file):
            return "训练帧解码失败：\(file)"
        }
    }
}

/// High-level on-device 3DGS trainer + GOF-TSDF mesh extractor for Jianshan v0.0.4 (RFC v3.0 §7–8).
public actor JianshanGaussianPipeline {

    public init() {}

    /// Trains a 3DGS scene from refined poses & MVS seed cloud, exports SPZ + PLY,
    /// and automatically extracts a measurable GOF-TSDF OBJ mesh.
    public func trainAndExtractMesh(
        captureDir: URL,
        frames: [KeyframeMeta],
        refinedPoses: [simd_float4x4],
        seedCloudPLY: URL,
        outputDirectory: URL,
        config: GaussianTrainingConfiguration,
        memoryTier: DeviceMemoryTier = .detectCurrent(),
        onProgress: @Sendable @escaping (Double, String) -> Void
    ) async throws -> GaussianPipelineOutput {
        guard frames.count == refinedPoses.count, frames.count >= 5 else {
            throw GaussianPipelineError.insufficientTrainingViews
        }

        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)
        onProgress(0.02, "正在加载 MVS 种子点云并初始化圆盘高斯...")

        let (seedPos, seedCol) = try loadBinarySeedPLY(at: seedCloudPLY)
        guard seedPos.shape[0] > 0 else {
            throw GaussianPipelineError.seedCloudEmpty
        }

        let model = GaussianModel.fromPointCloudDisc(
            positions: seedPos,
            colors: seedCol,
            kN: 16,
            kS: 3,
            rNormal: 0.3,
            initOpacity: 0.25,
            initScale: 1.0,
            scaleCap: 0.08,
            maxPoints: min(seedPos.shape[0], config.maxGaussians / 2)
        )

        onProgress(0.08, "正在准备训练视角（长边 \(config.trainingLongSidePx)px）...")

        let blackBG = MLXArray([Float(0), 0, 0], [3])
        var views: [TrainView] = []
        var viewmats: [[Float]] = []
        views.reserveCapacity(frames.count)
        viewmats.reserveCapacity(frames.count)

        for (idx, meta) in frames.enumerated() {
            let imgURL = resolveImageURL(for: meta, in: captureDir)
            let decoded = try decodeRGBUInt8(at: imgURL, targetLongSide: config.trainingLongSidePx)
            let vm = PoseConversion.viewmat(fromCameraToWorld: refinedPoses[idx])
            let rawK = parseIntrinsics(from: meta.intrinsics, width: decoded.origWidth, height: decoded.origHeight)
            let k = PoseConversion.scaledIntrinsics(
                fx: rawK.fx, fy: rawK.fy, cx: rawK.cx, cy: rawK.cy,
                originalWidth: decoded.origWidth, originalHeight: decoded.origHeight,
                scaledWidth: decoded.width, scaledHeight: decoded.height
            )
            let cam = Camera(
                viewmat: MLXArray(vm, [16]),
                intrinsics: MLXArray([k.fx, k.fy, k.cx, k.cy], [4]),
                width: decoded.width,
                height: decoded.height,
                tileSize: 16,
                background: blackBG
            )
            let imgArr = MLXArray(decoded.rgbBytes, [decoded.height, decoded.width, 3])
            eval(cam.viewmat, cam.intrinsics, imgArr)
            views.append(TrainView(camera: cam, image: imgArr, name: meta.imageFilename, weight: 1.0))
            viewmats.append(vm)
        }

        let sceneScale = TrainingDriver.sceneScale(viewmats: viewmats)
        let strategy = MCMCStrategy(capMax: config.maxGaussians)
        let plyURL = outputDirectory.appendingPathComponent("scene.ply")
        let spzURL = outputDirectory.appendingPathComponent("scene.spz")

        let geoReg: GeometryRegularization? = config.enableGOFGeometryReg ? GeometryRegularization() : nil
        let photoGains: PhotometricGainConfig? = config.enablePPISPExposureComp ? PhotometricGainConfig() : nil

        onProgress(0.12, "开始端侧 3DGS 训练（目标 \(config.targetIterations) 步）...")

        let result = try TrainingDriver.runTrainingLoop(
            model: model,
            views: views,
            sceneScale: sceneScale,
            iterations: config.targetIterations,
            meansLR: 1.6e-4,
            logEvery: 100,
            seed: 42,
            strategy: strategy,
            opacityReg: 0.01,
            scaleReg: 0.01,
            lambdaSSIM: 0.2,
            replayCache: .off,
            replayKMax: 64,
            outputPLY: plyURL,
            thumbnailPNG: nil,
            yUpWorld: true,
            maxScaleFraction: 0.5,
            seriousThrottleFactor: 1.0,
            enableBackgroundSH: true,
            backgroundSHDegree: 2,
            alphaLossWeight: 0.15,
            surfaceAlphaWeight: 0.0,
            maxShDegree: config.shDegree,
            coarseToFineFactor: 2,
            coarseToFineFraction: 0.30,
            fineResample: (1, 1),
            finalResample: nil,
            useEarlySH: true,
            geometryRegularization: geoReg,
            photometricGains: photoGains,
            onThermalThrottle: { state in
                if state != .normal {
                    onProgress(0.5, "设备偏热，已自动降频保护并继续训练...")
                }
            },
            onPreview: nil,
            onSnapshot: { _, step in
                let frac = 0.12 + 0.68 * min(1.0, Double(step) / Double(max(1, config.targetIterations)))
                onProgress(frac, "3DGS 训练中：第 \(step)/\(config.targetIterations) 步")
            },
            log: { _ in }
        )

        // Export SPZ compressed asset alongside PLY
        onProgress(0.82, "正在导出压缩 3DGS 资产（SPZ）...")
        if let loadedTable = try? SplatTable.readPLY(url: plyURL) {
            try SplatExporter.write(loadedTable, format: .spz, to: spzURL)
        }

        // Stage 5: GOF (T = 0.5) Surface Depth -> Two-Level Sparse TSDF -> Marching Cubes Mesh
        onProgress(0.86, "正在从 3DGS 场提取可量测三维网格（GOF-TSDF）...")
        let trainedModel = result.session?.trainer.model ?? model
        let cameras = views.map(\.camera)
        let depthViews = try GaussianOpacityField.surfaceDepthViews(
            model: trainedModel,
            cameras: cameras,
            shDegree: config.shDegree,
            parameters: .init(profile: .stochasticSolid),
            log: { _ in }
        )

        var tsdfParams = TSDFFusion.Parameters(
            voxelSize: 0.008,
            truncationVoxels: 4,
            maxVoxels: memoryTier.maxTSDFVoxels
        )
        if let median = GaussianOpacityField.medianDepth(depthViews) {
            tsdfParams.allocationMaxDepth = 2.5 * median
        }

        var meshURL: URL? = nil
        var vertexCount = 0
        var triangleCount = 0
        if !depthViews.isEmpty,
           let volume = TSDFFusion.integrate(views: depthViews, parameters: tsdfParams, log: { _ in }) {
            let rawMesh = MarchingCubes.extract(volume: volume, minWeight: 3.0)
            let cleaned = rawMesh.removingSmallComponents(minTriangles: 200)
            if cleaned.triangleCount > 0 {
                let objURL = outputDirectory.appendingPathComponent("raw_mesh.obj")
                try MeshOBJWriter.write(cleaned, to: objURL, comment: "Jianshan v0.0.4 GOF-TSDF Mesh")
                meshURL = objURL
                vertexCount = cleaned.vertexCount
                triangleCount = cleaned.triangleCount
            }
        }

        MLX.GPU.clearCache()
        onProgress(1.0, "真实空间（\(result.gaussianCount) 高斯）与伴生网格（\(triangleCount) 三角面）已就绪")

        return GaussianPipelineOutput(
            spzURL: FileManager.default.fileExists(atPath: spzURL.path) ? spzURL : plyURL,
            plyURL: plyURL,
            meshOBJURL: meshURL,
            gaussianCount: result.gaussianCount,
            iterationsCompleted: config.targetIterations,
            meshVertexCount: vertexCount,
            meshTriangleCount: triangleCount
        )
    }

    // MARK: - Helpers

    private func resolveImageURL(for meta: KeyframeMeta, in captureDir: URL) -> URL {
        let direct = captureDir.appendingPathComponent(meta.imageFilename)
        if FileManager.default.fileExists(atPath: direct.path) { return direct }
        let inImages = captureDir.appendingPathComponent("images").appendingPathComponent(meta.imageFilename)
        if FileManager.default.fileExists(atPath: inImages.path) { return inImages }
        return captureDir.appendingPathComponent("raw_capture/images").appendingPathComponent(meta.imageFilename)
    }

    private func decodeRGBUInt8(at url: URL, targetLongSide: Int) throws -> (rgbBytes: [UInt8], width: Int, height: Int, origWidth: Int, origHeight: Int) {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let origW = props[kCGImagePropertyPixelWidth] as? Int,
              let origH = props[kCGImagePropertyPixelHeight] as? Int else {
            throw GaussianPipelineError.imageDecodeFailed(url.lastPathComponent)
        }
        let thumbOpts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: max(128, targetLongSide)
        ]
        guard let cgImg = CGImageSourceCreateThumbnailAtIndex(src, 0, thumbOpts as CFDictionary) else {
            throw GaussianPipelineError.imageDecodeFailed(url.lastPathComponent)
        }
        let w = cgImg.width
        let h = cgImg.height
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        guard let ctx = CGContext(
            data: &rgba, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ) else {
            throw GaussianPipelineError.imageDecodeFailed(url.lastPathComponent)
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

    private func parseIntrinsics(from arr: [Float], width: Int, height: Int) -> Intrinsics {
        if arr.count == 9 && arr[0] > 10 && arr[4] > 10 {
            return (fx: arr[0], fy: arr[4], cx: arr[6], cy: arr[7])
        }
        let f = Float(max(width, height)) * 0.85
        return (fx: f, fy: f, cx: Float(width) * 0.5, cy: Float(height) * 0.5)
    }

    private func loadBinarySeedPLY(at url: URL) throws -> (positions: MLXArray, colors: MLXArray) {
        let data = try Data(contentsOf: url)
        guard let marker = "end_header\n".data(using: .utf8),
              let range = data.range(of: marker) else {
            throw GaussianPipelineError.seedCloudEmpty
        }
        let headerStr = String(decoding: data[..<range.upperBound], as: UTF8.self)
        var vertexCount = 0
        for line in headerStr.split(separator: "\n") {
            let parts = line.split(separator: " ")
            if parts.count == 3 && parts[0] == "element" && parts[1] == "vertex" {
                vertexCount = Int(parts[2]) ?? 0
            }
        }
        guard vertexCount > 0 else { throw GaussianPipelineError.seedCloudEmpty }
        let strideBytes = 15 // 3 * Float32 + 3 * UInt8
        let payloadStart = range.upperBound
        guard data.count >= payloadStart + vertexCount * strideBytes else {
            throw GaussianPipelineError.seedCloudEmpty
        }
        var pos = [Float](repeating: 0, count: vertexCount * 3)
        var col = [Float](repeating: 0, count: vertexCount * 3)
        data.withUnsafeBytes { raw in
            let base = raw.baseAddress!.advanced(by: payloadStart)
            for i in 0..<vertexCount {
                let ptr = base.advanced(by: i * strideBytes)
                var x: Float = 0, y: Float = 0, z: Float = 0
                memcpy(&x, ptr, 4)
                memcpy(&y, ptr.advanced(by: 4), 4)
                memcpy(&z, ptr.advanced(by: 8), 4)
                pos[i * 3 + 0] = x
                pos[i * 3 + 1] = y
                pos[i * 3 + 2] = z
                col[i * 3 + 0] = Float(ptr.load(fromByteOffset: 12, as: UInt8.self)) / 255.0
                col[i * 3 + 1] = Float(ptr.load(fromByteOffset: 13, as: UInt8.self)) / 255.0
                col[i * 3 + 2] = Float(ptr.load(fromByteOffset: 14, as: UInt8.self)) / 255.0
            }
        }
        return (MLXArray(pos, [vertexCount, 3]), MLXArray(col, [vertexCount, 3]))
    }
}

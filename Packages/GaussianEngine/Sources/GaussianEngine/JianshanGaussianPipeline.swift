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
    public let meshOBJURL: URL
    public let gaussianCount: Int
    public let iterationsCompleted: Int
    public let meshVertexCount: Int
    public let meshTriangleCount: Int

    public init(
        spzURL: URL,
        plyURL: URL,
        meshOBJURL: URL,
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
    case meshExtractionEmpty

    public var errorDescription: String? {
        switch self {
        case .seedCloudEmpty:
            return "MVS 种子点云为空，无法初始化 3DGS 场景"
        case .insufficientTrainingViews:
            return "可用训练视角不足，请采集更多清晰关键帧"
        case .meshExtractionEmpty:
            return "未能从 3DGS 场提取有效可测三角网格，请增加环绕扫描角度后重试"
        }
    }
}

/// High-level on-device 3DGS trainer + GOF-TSDF mesh extractor for Jianshan v0.0.4.
/// Uses Splatelier's mobile-calibrated Hybrid IGS+ preset (edge-guided Long-Axis-Split + dead/floater
/// pruning, MVS depth + GOF normal supervision) to produce crisp photorealistic 3DGS and metric-accurate
/// 6mm GOF-TSDF meshes in ARKit Y-up coordinates.
public actor JianshanGaussianPipeline {

    public init() {}

    public func trainAndExtractMesh(
        captureDir: URL,
        frames: [KeyframeMeta],
        refinedPoses: [simd_float4x4],
        seedCloudPLY: URL,
        mvsDepthViews: [Int: CostVolumeMVS.DepthView] = [:],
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

        let (rawPos, rawCol) = try CaptureDatasetLoader.readBinaryPointCloudPLY(from: seedCloudPLY)
        let seedCount = rawPos.count
        guard seedCount > 0 else {
            throw GaussianPipelineError.seedCloudEmpty
        }

        var posFlat = [Float]()
        var colFlat = [Float]()
        posFlat.reserveCapacity(seedCount * 3)
        colFlat.reserveCapacity(seedCount * 3)
        for i in 0..<seedCount {
            posFlat.append(rawPos[i].x)
            posFlat.append(rawPos[i].y)
            posFlat.append(rawPos[i].z)
            colFlat.append(Float(rawCol[i].x) / 255.0)
            colFlat.append(Float(rawCol[i].y) / 255.0)
            colFlat.append(Float(rawCol[i].z) / 255.0)
        }
        let seedPos = MLXArray(posFlat, [seedCount, 3])
        let seedCol = MLXArray(colFlat, [seedCount, 3])

        // Start at 5/6 of the cap with opaque (0.5) disc seeds so short mobile runs converge sharply
        let initialCap = max(1000, (config.maxGaussians * 5) / 6)
        let model = GaussianModel.fromPointCloudDisc(
            positions: seedPos,
            colors: seedCol,
            kN: 16,
            kS: 3,
            rNormal: 0.3,
            initOpacity: 0.5,
            initScale: 1.0,
            scaleCap: 0.08,
            maxPoints: min(seedCount, initialCap)
        )

        onProgress(0.08, "正在准备训练视角（长边 \(config.trainingLongSidePx)px）...")

        let blackBG = MLXArray([Float(0), 0, 0], [3])
        let tileSize = GPUCapability.supportsApple7GPU ? 8 : 16
        var views: [TrainView] = []
        var viewmats: [[Float]] = []
        views.reserveCapacity(frames.count)
        viewmats.reserveCapacity(frames.count)

        for (idx, meta) in frames.enumerated() {
            let imgURL = CaptureDatasetLoader.resolveImageURL(for: meta, in: captureDir)
            let decoded = try CaptureDatasetLoader.decodeFrame(at: imgURL, targetLongSide: config.trainingLongSidePx)
            let vm = PoseConversion.viewmat(fromCameraToWorld: refinedPoses[idx])
            let k = CaptureDatasetLoader.scaledIntrinsics(
                raw: meta.intrinsics,
                origW: decoded.origWidth, origH: decoded.origHeight,
                scaledW: decoded.width, scaledH: decoded.height
            )
            let cam = Camera(
                viewmat: MLXArray(vm, [16]),
                intrinsics: MLXArray([k.fx, k.fy, k.cx, k.cy], [4]),
                width: decoded.width,
                height: decoded.height,
                tileSize: tileSize,
                background: blackBG
            )
            let imgArr = MLXArray(decoded.rgbBytes, [decoded.height, decoded.width, 3])
            eval(cam.viewmat, cam.intrinsics, imgArr)

            let depthTarget: DepthTarget? = mvsDepthViews[idx].map { dv in
                DepthTarget(width: dv.width, height: dv.height, depth: dv.depth, intrinsics: dv.intrinsics)
            }
            views.append(TrainView(camera: cam, image: imgArr, name: meta.imageFilename, weight: 1.0, mvsDepth: depthTarget))
            viewmats.append(vm)
        }

        let sceneScale = TrainingDriver.sceneScale(viewmats: viewmats)
        let iters = max(200, config.targetIterations)
        let refineStart = max(100, iters / 5)
        let refineStop = max(refineStart + 1, (iters * 3) / 4)
        let refineEvery = max(25, (refineStop - refineStart) / 16)
        let strategy = IGSPlusStrategy(
            capMax: config.maxGaussians,
            refineStartIter: refineStart,
            refineStopIter: refineStop,
            refineEvery: refineEvery,
            minOpacity: 0.15,
            pruneDeadGaussians: true,
            bloatScaleMultiple: 100,
            faintPruneScaleMultiple: 1
        )
        let plyURL = outputDirectory.appendingPathComponent("scene.ply")
        let spzURL = outputDirectory.appendingPathComponent("scene.spz")

        let geoReg: GeometryRegularization? = config.enableGOFGeometryReg ? GeometryRegularization() : nil
        let photoGains: PhotometricGainConfig? = config.enablePPISPExposureComp ? PhotometricGainConfig() : nil
        let enableBgSH = GPUCapability.supportsApple7GPU

        onProgress(0.12, "开始端侧 3DGS 训练（目标 \(iters) 步）...")

        let result = try TrainingDriver.runTrainingLoop(
            model: model,
            views: views,
            sceneScale: sceneScale,
            iterations: iters,
            meansLR: 1.6e-4,
            logEvery: 100,
            seed: 42,
            strategy: strategy,
            opacityReg: 0.001,
            scaleReg: 0.001,
            lambdaSSIM: 0.5,
            replayCache: .off,
            replayKMax: 64,
            outputPLY: plyURL,
            thumbnailPNG: nil,
            yUpWorld: true,
            maxScaleFraction: 0.5,
            seriousThrottleFactor: 1.0,
            enableBackgroundSH: enableBgSH,
            backgroundSHDegree: 2,
            alphaLossWeight: enableBgSH ? 0.15 : 0.0,
            surfaceAlphaWeight: 0.0,
            maxShDegree: config.shDegree,
            coarseToFineFactor: 2,
            coarseToFineFraction: 0.35,
            fineResample: (1, 1),
            finalResample: nil,
            useEarlySH: true,
            shNLR: 2.5e-3,
            geometryRegularization: geoReg,
            photometricGains: photoGains,
            onThermalThrottle: { state in
                if state != .normal {
                    onProgress(0.5, "设备偏热，已自动降频保护并继续训练...")
                }
            },
            onPreview: nil,
            onSnapshot: { _, step in
                let frac = 0.12 + 0.68 * min(1.0, Double(step) / Double(iters))
                onProgress(frac, "3DGS 训练中：第 \(step)/\(iters) 步")
            },
            log: { _ in }
        )

        onProgress(0.82, "正在导出压缩 3DGS 资产（SPZ）...")
        let loadedTable = try SplatTable.readPLY(url: plyURL)
        try SplatExporter.write(loadedTable, format: .spz, to: spzURL)

        // Stage 5: GOF (T = 0.5) Surface Depth -> Two-Level Sparse TSDF (6mm) -> Marching Cubes Mesh (ARKit Y-up)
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
            voxelSize: 0.006,
            truncationVoxels: 4,
            maxVoxels: memoryTier.maxTSDFVoxels
        )
        if let median = GaussianOpacityField.medianDepth(depthViews) {
            tsdfParams.allocationMaxDepth = 2.5 * median
        }

        let objURL = outputDirectory.appendingPathComponent("raw_mesh.obj")
        guard !depthViews.isEmpty,
              let volume = TSDFFusion.integrate(views: depthViews, parameters: tsdfParams, log: { _ in }) else {
            throw GaussianPipelineError.meshExtractionEmpty
        }
        let rawMesh = MarchingCubes.extract(volume: volume, minWeight: 3.0)
        let cleaned = rawMesh.removingSmallComponents(minTriangles: 120)
        let finalMesh = cleaned.triangleCount > 0 ? cleaned : rawMesh
        guard finalMesh.triangleCount > 0 else {
            throw GaussianPipelineError.meshExtractionEmpty
        }
        try MeshOBJWriter.write(finalMesh, to: objURL, comment: "Jianshan v0.0.4 GOF-TSDF Mesh")

        MLX.GPU.clearCache()
        onProgress(1.0, "真实空间（\(result.gaussianCount) 高斯）与可测网格（\(finalMesh.triangleCount) 面）已就绪")

        return GaussianPipelineOutput(
            spzURL: spzURL,
            plyURL: plyURL,
            meshOBJURL: objURL,
            gaussianCount: result.gaussianCount,
            iterationsCompleted: iters,
            meshVertexCount: finalMesh.vertexCount,
            meshTriangleCount: finalMesh.triangleCount
        )
    }
}

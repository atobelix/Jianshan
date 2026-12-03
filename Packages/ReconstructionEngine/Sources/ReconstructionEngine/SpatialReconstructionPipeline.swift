import Foundation
import simd
import JianshanDomain
import ProjectStorage
import SpatialFusionCore
import GeometryCore
import GaussianEngine
#if canImport(UIKit)
import UIKit
#endif

/// Unified v0.0.4 Spatial Reconstruction Pipeline with strict hardware capability isolation:
/// - Apple7+ GPUs (A14 / iPhone 12 and newer, `quality != .preview`):
///     Full MLX + Slang pipeline: Frame Quality Filter -> ORB + Loop Closure + Square-Root BA
///     -> 512px 8-path SGM CostVolumeMVS -> Hybrid IGS+ 3DGS Training (with MVS depth supervision)
///     -> GOF (T = 0.5) Surface Depth 6mm TSDF + Marching Cubes Mesh (`raw_mesh.obj` + `scene.spz`).
/// - Pre-Apple7 GPUs (A12 / A13 such as iPhone XS Max, or `.preview` mode):
///     100% Zero-MLX Pure-Metal pipeline (never touches MLX so it never hangs or crashes on Apple5/6):
///     Frame Quality Filter -> Dynamic Depth Bounds (from verified VIO points) -> High-Res Pure-Metal MVS
///     -> Oriented 24-bit sRGB Surface-Disc 3DGS (`scene.spz`) + Co-Registered 6–8mm TSDF Surface Nets Mesh (`raw_mesh.obj`).
public actor SpatialReconstructionPipeline: TerrainReconstructor {

    public nonisolated var engineName: String {
        GPUCapability.supportsApple7GPU
            ? "见山 v0.0.4 端侧 BA + SGM-MVS + 3DGS / GOF 重建引擎"
            : "见山 v0.0.4 纯金属多视角 MVS + 定向面元 3DGS / TSDF 重建引擎"
    }

    private let pureMetalMVS = PureMetalMVSEngine()
    private var isCancelled = false
    private var backgroundSuspended = false

    public init() {}

    public func cancel() async {
        isCancelled = true
    }

    private func markBackgroundSuspended(_ value: Bool) {
        backgroundSuspended = value
    }

    public nonisolated func reconstruct(
        inputFramesDirectory: URL,
        outputModelURL: URL,
        quality: ReconstructionQuality
    ) -> AsyncThrowingStream<ReconstructionProgress, Error> {
        AsyncThrowingStream { continuation in
            let task = Task.detached(priority: .userInitiated) {
                do {
                    try await self.runPipeline(
                        inputFramesDirectory: inputFramesDirectory,
                        outputModelURL: outputModelURL,
                        quality: quality,
                        continuation: continuation
                    )
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in
                task.cancel()
                Task { await self.cancel() }
            }
        }
    }

    private func runPipeline(
        inputFramesDirectory: URL,
        outputModelURL: URL,
        quality: ReconstructionQuality,
        continuation: AsyncThrowingStream<ReconstructionProgress, Error>.Continuation
    ) async throws {
        isCancelled = false
        backgroundSuspended = false

        #if canImport(UIKit)
        let resignObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.willResignActiveNotification,
            object: nil,
            queue: nil
        ) { _ in
            Task { await self.markBackgroundSuspended(true) }
        }
        defer { NotificationCenter.default.removeObserver(resignObserver) }
        #endif

        let parentDir = outputModelURL.deletingLastPathComponent()
        let projectBundleDir = (parentDir.lastPathComponent == "reconstruction" || parentDir.lastPathComponent == "outputs")
            ? parentDir.deletingLastPathComponent()
            : parentDir
        let reconDir = projectBundleDir.appendingPathComponent("reconstruction", isDirectory: true)
        let outputsDir = projectBundleDir.appendingPathComponent("outputs", isDirectory: true)
        try FileManager.default.createDirectory(at: reconDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outputsDir, withIntermediateDirectories: true)

        continuation.yield(ReconstructionProgress(
            fractionCompleted: 0.03,
            stage: .preparing,
            message: "正在加载关键帧并执行物理运动模糊质检..."
        ))

        let allFrames = try CaptureDatasetLoader.loadKeyframes(from: inputFramesDirectory)
        guard allFrames.count >= 5 else {
            throw ReconstructionError.insufficientFrames(minimumRequired: 5)
        }

        try checkNotCancelledOrSuspended()
        let filterResult = JianshanFrameQualityFilter.filter(frames: allFrames, parameters: FrameQualityParameters())
        let activeIndices = filterResult.keptIndices.count >= 5 ? filterResult.keptIndices : Array(allFrames.indices)
        let selectedFrames = activeIndices.map { allFrames[$0] }

        // Strict hardware gate: mlx-swift requires Apple7+ (A14 / iPhone 12+).
        // Pre-Apple7 (A12 / A13) & `.preview` ALWAYS stay 100% Pure-Metal (zero MLX touch).
        if GPUCapability.supportsApple7GPU && quality != .preview {
            try await runApple7MLXPipeline(
                captureDir: inputFramesDirectory,
                activeIndices: activeIndices,
                selectedFrames: selectedFrames,
                reconDir: reconDir,
                outputsDir: outputsDir,
                outputModelURL: outputModelURL,
                quality: quality,
                continuation: continuation
            )
        } else {
            try await runPureMetalPipeline(
                captureDir: inputFramesDirectory,
                projectBundleDir: projectBundleDir,
                frames: selectedFrames,
                outputsDir: outputsDir,
                outputModelURL: outputModelURL,
                quality: quality,
                continuation: continuation
            )
        }
    }

    // MARK: - Apple7+ Full MLX Pipeline (BA + 8-Path SGM MVS + Hybrid IGS+ 3DGS + GOF-TSDF)

    private func runApple7MLXPipeline(
        captureDir: URL,
        activeIndices: [Int],
        selectedFrames: [KeyframeMeta],
        reconDir: URL,
        outputsDir: URL,
        outputModelURL: URL,
        quality: ReconstructionQuality,
        continuation: AsyncThrowingStream<ReconstructionProgress, Error>.Continuation
    ) async throws {
        let preprocessor = JianshanGeometryPreprocessor()
        let gaussianPipeline = JianshanGaussianPipeline()
        try checkNotCancelledOrSuspended()
        continuation.yield(ReconstructionProgress(
            fractionCompleted: 0.08,
            stage: .matchingFeatures,
            message: "正在执行全局光束法平差（\(selectedFrames.count) 帧）..."
        ))

        let baResult = try await preprocessor.runBundleAdjustment(
            captureDir: captureDir,
            frameIndices: activeIndices
        ) { frac, msg in
            continuation.yield(ReconstructionProgress(
                fractionCompleted: 0.08 + 0.16 * frac,
                stage: .matchingFeatures,
                message: msg
            ))
        }

        try checkNotCancelledOrSuspended()
        let stage3PLY = reconDir.appendingPathComponent("stage3_seed_cloud.ply")
        continuation.yield(ReconstructionProgress(
            fractionCompleted: 0.25,
            stage: .denseReconstruction,
            message: "正在执行 8 路径 SGM 多视角稠密立体匹配..."
        ))

        let mvsOut = try await preprocessor.runCostVolumeMVS(
            captureDir: captureDir,
            frameIndices: activeIndices,
            refinedPoses: baResult.poses,
            landmarks: baResult.landmarks,
            outputSeedPLY: stage3PLY
        ) { frac, msg in
            continuation.yield(ReconstructionProgress(
                fractionCompleted: 0.25 + 0.20 * frac,
                stage: .denseReconstruction,
                message: msg
            ))
        }

        try checkNotCancelledOrSuspended()
        let memoryTier = DeviceMemoryTier.detectCurrent()
        let trainingConfig = GaussianTrainingConfiguration(quality: quality, memoryTier: memoryTier)
        continuation.yield(ReconstructionProgress(
            fractionCompleted: 0.46,
            stage: .texturing,
            message: "开始端侧 3DGS 辐射场训练（种子点 \(mvsOut.pointCount)）..."
        ))

        let gsOut = try await gaussianPipeline.trainAndExtractMesh(
            captureDir: captureDir,
            frames: selectedFrames,
            refinedPoses: baResult.poses,
            seedCloudPLY: stage3PLY,
            mvsDepthViews: mvsOut.depthViews,
            outputDirectory: outputsDir,
            config: trainingConfig,
            memoryTier: memoryTier
        ) { frac, msg in
            continuation.yield(ReconstructionProgress(
                fractionCompleted: 0.46 + 0.53 * frac,
                stage: .texturing,
                message: msg
            ))
        }

        try copyCanonicalMesh(from: gsOut.meshOBJURL, to: outputModelURL)

        continuation.yield(ReconstructionProgress(
            fractionCompleted: 1.0,
            stage: .completed,
            message: String(
                format: "3DGS（%d 高斯）与可测网格（%d 面，BA %.2fpx）重建完成",
                gsOut.gaussianCount, gsOut.meshTriangleCount, baResult.rmsePx
            ),
            outputModelURL: gsOut.spzURL
        ))
    }

    // MARK: - Universal Zero-MLX Pure-Metal Pipeline (A12/A13 XS Max through A18)

    private func runPureMetalPipeline(
        captureDir: URL,
        projectBundleDir: URL,
        frames: [KeyframeMeta],
        outputsDir: URL,
        outputModelURL: URL,
        quality: ReconstructionQuality,
        continuation: AsyncThrowingStream<ReconstructionProgress, Error>.Continuation
    ) async throws {
        // Subsample evenly if > 48 frames so 4GB RAM devices stay cool & fast without memory spikes
        let maxFrames = quality == .high ? 56 : (quality == .standard ? 44 : 28)
        let workingFrames: [KeyframeMeta]
        if frames.count > maxFrames {
            workingFrames = (0..<maxFrames).map { frames[$0 * frames.count / maxFrames] }
        } else {
            workingFrames = frames
        }

        let mvsLongSide = quality == .high ? 512 : (quality == .standard ? 448 : 352)
        let numDepths = quality == .preview ? 48 : 64
        let poses = workingFrames.map { CaptureDatasetLoader.matrix4x4(fromColumnMajor16: $0.cameraTransform) }
        let sparseAnchors = loadVerifiedVIOAnchors(in: projectBundleDir)

        continuation.yield(ReconstructionProgress(
            fractionCompleted: 0.08,
            stage: .matchingFeatures,
            message: "正在解码 \(workingFrames.count) 帧并计算纯金属 Census 特征..."
        ))

        var mvsFrames: [PureMetalMVSEngine.Keyframe] = []
        mvsFrames.reserveCapacity(workingFrames.count)

        for (idx, meta) in workingFrames.enumerated() {
            try checkNotCancelledOrSuspended()
            await Task.yield()
            let imgURL = CaptureDatasetLoader.resolveImageURL(for: meta, in: captureDir)
            let decoded = try CaptureDatasetLoader.decodeFrame(at: imgURL, targetLongSide: mvsLongSide)
            let k = CaptureDatasetLoader.scaledIntrinsics(
                raw: meta.intrinsics,
                origW: decoded.origWidth, origH: decoded.origHeight,
                scaledW: decoded.width, scaledH: decoded.height
            )
            let census = pureMetalMVS.computeCensus(luma: decoded.lumaBytes, width: decoded.width, height: decoded.height)
            guard census.count == decoded.width * decoded.height else { continue }
            mvsFrames.append(PureMetalMVSEngine.Keyframe(
                index: idx,
                width: decoded.width,
                height: decoded.height,
                fx: k.fx, fy: k.fy, cx: k.cx, cy: k.cy,
                cameraToWorld: poses[idx],
                luma: decoded.lumaBytes,
                rgba: decoded.rgbaBytes,
                census: census
            ))
            if idx % 4 == 0 {
                continuation.yield(ReconstructionProgress(
                    fractionCompleted: 0.08 + 0.14 * Double(idx + 1) / Double(workingFrames.count),
                    stage: .matchingFeatures,
                    message: "特征提取 \(idx + 1)/\(workingFrames.count)..."
                ))
            }
        }
        guard mvsFrames.count >= 3 else {
            throw ReconstructionError.insufficientFrames(minimumRequired: 5)
        }

        // Dynamic per-scene depth bounds from verified VIO points (concentrates all 64 depth planes on the target)
        let (depthMin, depthMax) = estimateSceneDepthBounds(poses: poses, landmarks: sparseAnchors)

        for i in mvsFrames.indices {
            try checkNotCancelledOrSuspended()
            await Task.yield()
            let refs = PureMetalMVSEngine.selectReferences(
                target: mvsFrames[i],
                candidates: mvsFrames,
                maxRefs: 4,
                minBaseline: 0.03,
                maxBaseline: 1.8,
                maxAngleDeg: 48.0
            )
            if !refs.isEmpty,
               let raw = pureMetalMVS.estimateDepth(target: mvsFrames[i], references: refs, depthMin: depthMin, depthMax: depthMax, numDepths: numDepths) {
                mvsFrames[i].rawDepth = raw.depths
                mvsFrames[i].rawConf = raw.confidence
            }
            continuation.yield(ReconstructionProgress(
                fractionCompleted: 0.22 + 0.30 * Double(i + 1) / Double(mvsFrames.count),
                stage: .denseReconstruction,
                message: "多视角稠密立体匹配 \(i + 1)/\(mvsFrames.count)..."
            ))
        }

        // Multi-view geometric consistency check + High-Res 3D Volumetric TSDF Fusion
        let voxelSize: Float = quality == .high ? 0.007 : (quality == .standard ? 0.009 : 0.012)
        let tsdf = TSDFFusionEngine(voxelSize: voxelSize, maxChunks: 6144)
        var verifiedViews: [PureMetalSurfaceSplatBuilder.VerifiedDepthView] = []
        verifiedViews.reserveCapacity(mvsFrames.count)

        for i in mvsFrames.indices {
            try checkNotCancelledOrSuspended()
            await Task.yield()
            guard let rawD = mvsFrames[i].rawDepth, let rawC = mvsFrames[i].rawConf else { continue }
            let neighbors: [(kf: PureMetalMVSEngine.Keyframe, depth: [Float])] = mvsFrames.enumerated().compactMap { j, other in
                guard j != i, let d = other.rawDepth else { return nil }
                let dist = simd_distance(mvsFrames[i].cameraCenter, other.cameraCenter)
                guard dist >= 0.02, dist <= 1.8 else { return nil }
                return (other, d)
            }
            var chosen = pureMetalMVS.filterConsistency(
                target: mvsFrames[i],
                targetDepth: rawD,
                targetConf: rawC,
                neighbors: Array(neighbors.prefix(6)),
                minConsistent: neighbors.count >= 2 ? 2 : 1,
                maxRelError: 0.035
            )
            if chosen.validPixelCount < 120 && !neighbors.isEmpty {
                chosen = pureMetalMVS.filterConsistency(
                    target: mvsFrames[i],
                    targetDepth: rawD,
                    targetConf: rawC,
                    neighbors: Array(neighbors.prefix(6)),
                    minConsistent: 1,
                    maxRelError: 0.055
                )
            }
            guard chosen.validPixelCount >= 80 else { continue }

            let fusionInput = FusionDepthInput(
                width: mvsFrames[i].width,
                height: mvsFrames[i].height,
                depths: chosen.depths,
                confidence: chosen.confidence,
                rgbBytes: mvsFrames[i].rgba,
                camToWorld: mvsFrames[i].cameraToWorld,
                fx: mvsFrames[i].fx,
                fy: mvsFrames[i].fy,
                cx: mvsFrames[i].cx,
                cy: mvsFrames[i].cy,
                isLiDAR: false
            )
            _ = await tsdf.integrate(fusionInput, sampleStride: 1, frameBaseWeight: 1.0, preferGPU: true)
            verifiedViews.append(PureMetalSurfaceSplatBuilder.VerifiedDepthView(
                width: mvsFrames[i].width,
                height: mvsFrames[i].height,
                fx: mvsFrames[i].fx, fy: mvsFrames[i].fy, cx: mvsFrames[i].cx, cy: mvsFrames[i].cy,
                cameraToWorld: mvsFrames[i].cameraToWorld,
                depths: chosen.depths,
                confidence: chosen.confidence,
                rgba: mvsFrames[i].rgba
            ))

            continuation.yield(ReconstructionProgress(
                fractionCompleted: 0.52 + 0.22 * Double(i + 1) / Double(mvsFrames.count),
                stage: .denseReconstruction,
                message: "多视角几何一致性融合 \(i + 1)/\(mvsFrames.count)..."
            ))
        }

        guard verifiedViews.count >= 2 else {
            throw ReconstructionError.sessionFailed("多视角一致性有效帧不足，请缓慢环绕扫描纹理丰富的目标物体。")
        }

        // Extract clean measurable 3D mesh & upgrade vertex colors to 24-bit full-resolution sRGB
        try checkNotCancelledOrSuspended()
        continuation.yield(ReconstructionProgress(
            fractionCompleted: 0.78,
            stage: .smoothingIterations,
            message: "正在抽取高精度可测 3D 网格并映射真彩色..."
        ))

        let rawMesh = await tsdf.extractFullTerrainMesh(minConfidenceWeight: 1.0)
        let cleaned = MeshPostProcessor.cleanAndSmooth(rawMesh, smoothingIterations: 2, minComponentTriangles: 48)
        let baseMesh = cleaned.triangles.isEmpty ? rawMesh : cleaned
        guard !baseMesh.triangles.isEmpty else {
            throw ReconstructionError.sessionFailed("体素融合后未提取到有效三维表面，请增加扫描角度后重试。")
        }
        let coloredMesh = PureMetalSurfaceSplatBuilder.recolorMesh(baseMesh, using: verifiedViews)

        let meshIO = TerrainMeshIO()
        let canonicalOBJ = outputsDir.appendingPathComponent("raw_mesh.obj")
        try meshIO.writeOBJ(coloredMesh, to: canonicalOBJ)
        try copyCanonicalMesh(from: canonicalOBJ, to: outputModelURL)

        // Export photorealistic oriented surface-disc 3D Gaussian Splat (.spz) for MetalSplatter
        if quality != .preview {
            try checkNotCancelledOrSuspended()
            continuation.yield(ReconstructionProgress(
                fractionCompleted: 0.88,
                stage: .texturing,
                message: "正在生成定向表面圆盘 3DGS 真实空间（SPZ）..."
            ))
            let spzURL = outputsDir.appendingPathComponent("scene.spz")
            let splatVoxel: Float = quality == .high ? 0.004 : 0.0055
            let maxSplats = quality == .high ? 220_000 : 150_000
            let splatCount = try await PureMetalSurfaceSplatBuilder.buildAndWriteSPZ(
                views: verifiedViews,
                voxelSizeMeters: splatVoxel,
                maxSplats: maxSplats,
                to: spzURL
            )
            if splatCount > 0 {
                continuation.yield(ReconstructionProgress(
                    fractionCompleted: 1.0,
                    stage: .completed,
                    message: "3DGS 面元空间（\(splatCount) 高斯）与可测网格（\(coloredMesh.triangles.count) 面）重建完成",
                    outputModelURL: spzURL
                ))
                return
            }
        }

        continuation.yield(ReconstructionProgress(
            fractionCompleted: 1.0,
            stage: .completed,
            message: "纯金属多视角 3D 网格重建完成（\(coloredMesh.triangles.count) 三角面）",
            outputModelURL: outputModelURL
        ))
    }

    // MARK: - Helpers

    private func loadVerifiedVIOAnchors(in projectBundleDir: URL) -> [SIMD3<Float>] {
        let previewURL = projectBundleDir.appendingPathComponent("reconstruction/preview_cloud.ply")
        guard FileManager.default.fileExists(atPath: previewURL.path),
              let mesh = try? TerrainMeshIO().readPLY(from: previewURL) else {
            return []
        }
        return mesh.vertices.compactMap { v in
            v.count == 3 ? SIMD3<Float>(Float(v[0]), Float(v[1]), Float(v[2])) : nil
        }
    }

    private func estimateSceneDepthBounds(poses: [simd_float4x4], landmarks: [SIMD3<Float>]) -> (Float, Float) {
        guard !poses.isEmpty, !landmarks.isEmpty else { return (0.20, 3.2) }
        var zs: [Float] = []
        zs.reserveCapacity(landmarks.count * min(poses.count, 8))
        let step = max(1, poses.count / 8)
        for idx in stride(from: 0, to: poses.count, by: step) {
            let w2c = poses[idx].inverse
            for p in landmarks {
                let cam = w2c * SIMD4<Float>(p.x, p.y, p.z, 1.0)
                let z = -cam.z
                if z > 0.12 && z < 15.0 { zs.append(z) }
            }
        }
        guard zs.count >= 8 else { return (0.20, 3.2) }
        zs.sort()
        let lo = max(0.16, zs[Int(Float(zs.count) * 0.05)] * 0.65)
        let hi = min(10.0, max(lo + 0.5, zs[Int(Float(zs.count) * 0.95)] * 1.45))
        return (lo, hi)
    }

    private func copyCanonicalMesh(from src: URL, to dst: URL) throws {
        guard src != dst else { return }
        if FileManager.default.fileExists(atPath: dst.path) {
            try? FileManager.default.removeItem(at: dst)
        }
        try FileManager.default.copyItem(at: src, to: dst)
    }

    private func checkNotCancelledOrSuspended() throws {
        if isCancelled || Task.isCancelled {
            throw CancellationError()
        }
        if backgroundSuspended {
            throw ReconstructionError.sessionFailed("应用已切至后台，请返回前台重新点击开始重建。")
        }
    }
}

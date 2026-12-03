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

/// Unified v0.0.4 Spatial Reconstruction Pipeline:
/// - Stage 1: Physical motion-blur & exposure keyframe filtering (`JianshanFrameQualityFilter`)
/// - Stage 2: ORB feature matching + spatial loop closure + Square-Root Bundle Adjustment (`JianshanGeometryPreprocessor`)
/// - Stage 3–5 (`.standard` / `.high`):
///     8-path SGM CostVolume MVS -> Binary Seed Cloud -> On-Device 3DGS Training (`.spz` + `.ply`)
///     -> GOF (T = 0.5) Surface Depth TSDF + Marching Cubes Measurable Mesh (`raw_mesh.obj`)
/// - Preview mode (`.preview`):
///     BA-refined poses + dynamic-depth Pure-Metal MVS + 8mm TSDF Surface Nets mesh.
public actor SpatialReconstructionPipeline: TerrainReconstructor {

    public nonisolated var engineName: String {
        "见山 v0.0.4 端侧 BA + SGM-MVS + 3DGS / GOF 可测重建引擎"
    }

    private let preprocessor = JianshanGeometryPreprocessor()
    private let gaussianPipeline = JianshanGaussianPipeline()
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
            let task = Task {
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

        // Stage 1: Frame Quality Filtering
        let allFrames = try CaptureDatasetLoader.loadKeyframes(from: inputFramesDirectory)
        guard allFrames.count >= 5 else {
            throw ReconstructionError.insufficientFrames(minimumRequired: 5)
        }

        try checkNotCancelledOrSuspended()
        let keptIndices = try await preprocessor.runFrameFilter(
            captureDir: inputFramesDirectory,
            parameters: FrameQualityParameters()
        )
        let activeIndices = keptIndices.count >= 5 ? keptIndices : Array(allFrames.indices)
        let selectedFrames = activeIndices.map { allFrames[$0] }

        // Stage 2: ORB + Spatial Loop Closure + Square-Root Bundle Adjustment
        try checkNotCancelledOrSuspended()
        continuation.yield(ReconstructionProgress(
            fractionCompleted: 0.08,
            stage: .matchingFeatures,
            message: "正在执行全局光束法平差（\(selectedFrames.count) 帧）..."
        ))

        let baResult = try await preprocessor.runBundleAdjustment(
            captureDir: inputFramesDirectory,
            frameIndices: activeIndices
        ) { frac, msg in
            continuation.yield(ReconstructionProgress(
                fractionCompleted: 0.08 + 0.16 * frac,
                stage: .matchingFeatures,
                message: msg
            ))
        }
        let refinedPoses = baResult.poses
        let landmarks = baResult.landmarks

        // Preview-only fast geometric mesh path (uses BA-refined poses + dynamic depth bounds)
        if quality == .preview {
            try await runFastPreviewMesh(
                captureDir: inputFramesDirectory,
                frames: selectedFrames,
                refinedPoses: refinedPoses,
                landmarks: landmarks,
                outputsDir: outputsDir,
                outputModelURL: outputModelURL,
                continuation: continuation
            )
            return
        }

        // Stage 3: CostVolume MVS (512px + 8-Path SGM + Galliani Multi-View Consistency Fusion)
        try checkNotCancelledOrSuspended()
        let stage3PLY = reconDir.appendingPathComponent("stage3_seed_cloud.ply")
        continuation.yield(ReconstructionProgress(
            fractionCompleted: 0.25,
            stage: .denseReconstruction,
            message: "正在执行 8 路径 SGM 多视角稠密立体匹配..."
        ))

        let mvsOut = try await preprocessor.runCostVolumeMVS(
            captureDir: inputFramesDirectory,
            frameIndices: activeIndices,
            refinedPoses: refinedPoses,
            landmarks: landmarks,
            outputSeedPLY: stage3PLY
        ) { frac, msg in
            continuation.yield(ReconstructionProgress(
                fractionCompleted: 0.25 + 0.20 * frac,
                stage: .denseReconstruction,
                message: msg
            ))
        }

        // Stage 4–5: On-Device 3DGS Training (with MVS depth supervision) + GOF Surface Depth Mesh
        try checkNotCancelledOrSuspended()
        let memoryTier = DeviceMemoryTier.detectCurrent()
        let trainingConfig = GaussianTrainingConfiguration(quality: quality, memoryTier: memoryTier)
        continuation.yield(ReconstructionProgress(
            fractionCompleted: 0.46,
            stage: .texturing,
            message: "开始端侧 3DGS 辐射场训练（种子点 \(mvsOut.pointCount)）..."
        ))

        let gsOut = try await gaussianPipeline.trainAndExtractMesh(
            captureDir: inputFramesDirectory,
            frames: selectedFrames,
            refinedPoses: refinedPoses,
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

        if outputModelURL != gsOut.meshOBJURL {
            if FileManager.default.fileExists(atPath: outputModelURL.path) {
                try? FileManager.default.removeItem(at: outputModelURL)
            }
            try FileManager.default.copyItem(at: gsOut.meshOBJURL, to: outputModelURL)
        }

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

    // MARK: - Fast Preview Mesh Path (quality == .preview)

    private func runFastPreviewMesh(
        captureDir: URL,
        frames: [KeyframeMeta],
        refinedPoses: [simd_float4x4],
        landmarks: [SIMD3<Float>],
        outputsDir: URL,
        outputModelURL: URL,
        continuation: AsyncThrowingStream<ReconstructionProgress, Error>.Continuation
    ) async throws {
        let mvsLongSide = 384
        var mvsFrames: [PureMetalMVSEngine.Keyframe] = []
        mvsFrames.reserveCapacity(frames.count)

        for (idx, meta) in frames.enumerated() {
            try checkNotCancelledOrSuspended()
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
                cameraToWorld: refinedPoses[idx],
                luma: decoded.lumaBytes,
                rgba: decoded.rgbaBytes,
                census: census
            ))
        }
        guard mvsFrames.count >= 3 else {
            throw ReconstructionError.insufficientFrames(minimumRequired: 5)
        }

        // Dynamic depth range derived from BA landmarks (never hardcoded 0.22..5.0m)
        let (depthMin, depthMax) = estimateSceneDepthBounds(poses: refinedPoses, landmarks: landmarks)

        for i in mvsFrames.indices {
            try checkNotCancelledOrSuspended()
            let refs = PureMetalMVSEngine.selectReferences(
                target: mvsFrames[i],
                candidates: mvsFrames,
                maxRefs: 4,
                minBaseline: 0.03,
                maxBaseline: 1.8,
                maxAngleDeg: 50.0
            )
            if !refs.isEmpty,
               let raw = pureMetalMVS.estimateDepth(target: mvsFrames[i], references: refs, depthMin: depthMin, depthMax: depthMax, numDepths: 64) {
                mvsFrames[i].rawDepth = raw.depths
                mvsFrames[i].rawConf = raw.confidence
            }
            continuation.yield(ReconstructionProgress(
                fractionCompleted: 0.25 + 0.35 * Double(i + 1) / Double(mvsFrames.count),
                stage: .denseReconstruction,
                message: "快速稠密匹配 \(i + 1)/\(mvsFrames.count)..."
            ))
        }

        let tsdf = TSDFFusionEngine(voxelSize: 0.010, maxChunks: 6144)
        var integratedFrames = 0
        for i in mvsFrames.indices {
            try checkNotCancelledOrSuspended()
            guard let rawD = mvsFrames[i].rawDepth, let rawC = mvsFrames[i].rawConf else { continue }
            let neighbors: [(kf: PureMetalMVSEngine.Keyframe, depth: [Float])] = mvsFrames.enumerated().compactMap { j, other in
                guard j != i, let d = other.rawDepth else { return nil }
                let dist = simd_distance(mvsFrames[i].cameraCenter, other.cameraCenter)
                guard dist >= 0.02, dist <= 1.8 else { return nil }
                return (other, d)
            }
            let chosen = pureMetalMVS.filterConsistency(
                target: mvsFrames[i],
                targetDepth: rawD,
                targetConf: rawC,
                neighbors: Array(neighbors.prefix(6)),
                minConsistent: neighbors.count >= 2 ? 2 : 1,
                maxRelError: 0.04
            )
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
            integratedFrames += 1
        }

        guard integratedFrames >= 2 else {
            throw ReconstructionError.sessionFailed("多视角一致性有效帧不足，请缓慢环绕扫描目标物体。")
        }

        let rawMesh = await tsdf.extractFullTerrainMesh(minConfidenceWeight: 1.0)
        let cleaned = MeshPostProcessor.cleanAndSmooth(rawMesh, smoothingIterations: 2, minComponentTriangles: 48)
        let finalMesh = cleaned.triangles.isEmpty ? rawMesh : cleaned
        guard !finalMesh.triangles.isEmpty else {
            throw ReconstructionError.sessionFailed("体素融合后未提取到有效三维表面，请增加拍摄角度后重试。")
        }

        let meshIO = TerrainMeshIO()
        let canonicalOBJ = outputsDir.appendingPathComponent("raw_mesh.obj")
        try meshIO.writeOBJ(finalMesh, to: canonicalOBJ)
        if outputModelURL != canonicalOBJ {
            if FileManager.default.fileExists(atPath: outputModelURL.path) {
                try? FileManager.default.removeItem(at: outputModelURL)
            }
            try FileManager.default.copyItem(at: canonicalOBJ, to: outputModelURL)
        }

        continuation.yield(ReconstructionProgress(
            fractionCompleted: 1.0,
            stage: .completed,
            message: "快速预览网格重建完成（\(finalMesh.triangles.count) 三角面）",
            outputModelURL: outputModelURL
        ))
    }

    private func estimateSceneDepthBounds(poses: [simd_float4x4], landmarks: [SIMD3<Float>]) -> (Float, Float) {
        guard !poses.isEmpty, !landmarks.isEmpty else { return (0.20, 3.5) }
        var zs: [Float] = []
        zs.reserveCapacity(landmarks.count * min(poses.count, 8))
        let step = max(1, poses.count / 8)
        for idx in stride(from: 0, to: poses.count, by: step) {
            let w2c = poses[idx].inverse
            for p in landmarks {
                let cam = w2c * SIMD4<Float>(p.x, p.y, p.z, 1.0)
                let z = -cam.z
                if z > 0.1 && z < 20.0 { zs.append(z) }
            }
        }
        guard zs.count >= 8 else { return (0.20, 3.5) }
        zs.sort()
        let lo = max(0.15, zs[Int(Float(zs.count) * 0.05)] * 0.65)
        let hi = min(15.0, max(lo + 0.5, zs[Int(Float(zs.count) * 0.95)] * 1.45))
        return (lo, hi)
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

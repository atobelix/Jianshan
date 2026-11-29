import Foundation
import Metal
import simd
import JianshanDomain
import ProjectStorage
import SpatialFusionCore
import GeometryCore
import GaussianEngine
#if canImport(UIKit)
import UIKit
#endif

/// v0.0.4 Spatial Reconstruction Pipeline (RFC v3.0 Appendix C.5):
/// Stage 1: Physical motion-blur frame filtering (`JianshanGeometryPreprocessor`)
/// Stage 2: GPU ORB + ARKit Square-Root Bundle Adjustment
/// Stage 3: CostVolume Multi-View Stereo (Plane-Sweep + 8-path SIMD SGM)
/// Stage 4: On-device 3DGS Training (`JianshanGaussianPipeline`) -> SPZ + PLY
/// Stage 5: GOF (T=0.5) Surface Depth -> Sparse TSDF -> Marching Cubes OBJ Mesh
///
/// Includes resumable `ReconstructionCheckpoint` persistence and foreground/background suspension guard.
public actor SpatialReconstructionPipeline: TerrainReconstructor {

    public nonisolated var engineName: String {
        "见山 v0.0.4 纯视觉多视角 BA + MVS + 3DGS 端侧重建引擎"
    }

    private let preprocessor = JianshanGeometryPreprocessor()
    private let gaussianPipeline = JianshanGaussianPipeline()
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

        let projectBundleDir = outputModelURL.deletingLastPathComponent()
        let reconDir = projectBundleDir.appendingPathComponent("reconstruction", isDirectory: true)
        let outputsDir = projectBundleDir.appendingPathComponent("outputs", isDirectory: true)
        try FileManager.default.createDirectory(at: reconDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outputsDir, withIntermediateDirectories: true)

        let checkpointURL = reconDir.appendingPathComponent("checkpoint.json")
        let memoryTier = DeviceMemoryTier.detectCurrent()
        let trainingConfig = GaussianTrainingConfiguration(quality: quality, memoryTier: memoryTier)
        let configHash = "\(quality.rawValue)_\(memoryTier.rawValue)_\(trainingConfig.targetIterations)"

        var checkpoint = loadCheckpoint(at: checkpointURL, expectedConfigHash: configHash)
            ?? JianshanDomain.ReconstructionCheckpoint(
                projectID: UUID(),
                configHash: configHash,
                completedStage: .notStarted,
                trainingTargetSteps: trainingConfig.targetIterations
            )

        continuation.yield(ReconstructionProgress(
            fractionCompleted: 0.02,
            stage: .preparing,
            message: checkpoint.completedStage > .notStarted
                ? "检测到断点检查点，正在从 Stage \(checkpoint.completedStage.rawValue) 续算..."
                : "正在初始化 v0.0.4 多视角 3DGS 重建管线..."
        ))

        let allFrames = try loadAllKeyframes(from: inputFramesDirectory)

        // Pre-Apple7 GPUs (A12/A13, e.g. iPhone XS Max) do not support MLX / Slang SIMD-group kernels.
        // Fall back cleanly to true 3D volumetric SpatialFusionCore TSDF + Surface Nets (not 2.5D terrain).
        let supportsApple7GPU = MTLCreateSystemDefaultDevice()?.supportsFamily(.apple7) ?? false
        if !supportsApple7GPU {
            try await runVolumetricTSDFFallback(
                projectBundleDir: projectBundleDir,
                frames: allFrames,
                outputModelURL: outputModelURL,
                quality: quality,
                continuation: continuation
            )
            return
        }

        // Stage 1: Frame Quality Filtering
        let stage1File = reconDir.appendingPathComponent("stage1_filtered.json")
        let keptIndices: [Int]
        if checkpoint.completedStage >= .stage1FrameFilterDone,
           let cached = try? JSONDecoder().decode([Int].self, from: Data(contentsOf: stage1File)),
           cached.count >= 5 {
            keptIndices = cached
        } else {
            try checkNotCancelledOrSuspended()
            continuation.yield(ReconstructionProgress(
                fractionCompleted: 0.06,
                stage: .filteringOutliers,
                message: "Stage 1/5：正在基于物理运动模糊清洗关键帧..."
            ))
            keptIndices = try await preprocessor.runFrameFilter(
                captureDir: inputFramesDirectory,
                parameters: FrameQualityParameters()
            )
            try JSONEncoder().encode(keptIndices).write(to: stage1File, options: .atomic)
            checkpoint.completedStage = .stage1FrameFilterDone
            checkpoint.stage1FilteredFile = stage1File.lastPathComponent
            saveCheckpoint(checkpoint, to: checkpointURL)
        }

        // Stage 2: GPU ORB + ARKit Square-Root Bundle Adjustment
        struct PersistedBA: Codable {
            let poses: [[Float]]
            let landmarks: [[Float]]
            let rmsePx: Float
        }
        let stage2File = reconDir.appendingPathComponent("stage2_refined_poses.json")
        let refinedPoses: [simd_float4x4]
        let landmarks: [SIMD3<Float>]
        if checkpoint.completedStage >= .stage2BundleAdjustmentDone,
           let cached = try? JSONDecoder().decode(PersistedBA.self, from: Data(contentsOf: stage2File)),
           cached.poses.count == keptIndices.count {
            refinedPoses = cached.poses.map(matrixFromFlat16)
            landmarks = cached.landmarks.map { SIMD3<Float>($0[0], $0[1], $0[2]) }
        } else {
            try checkNotCancelledOrSuspended()
            let baOut = try await preprocessor.runBundleAdjustment(
                captureDir: inputFramesDirectory,
                frameIndices: keptIndices
            ) { frac, msg in
                continuation.yield(ReconstructionProgress(
                    fractionCompleted: 0.12 + 0.16 * frac,
                    stage: .matchingFeatures,
                    message: "Stage 2/5：\(msg)"
                ))
            }
            refinedPoses = baOut.poses
            landmarks = baOut.landmarks
            let persisted = PersistedBA(
                poses: refinedPoses.map(flat16FromMatrix),
                landmarks: landmarks.map { [$0.x, $0.y, $0.z] },
                rmsePx: baOut.rmsePx
            )
            try JSONEncoder().encode(persisted).write(to: stage2File, options: .atomic)
            checkpoint.completedStage = .stage2BundleAdjustmentDone
            checkpoint.stage2RefinedPosesFile = stage2File.lastPathComponent
            saveCheckpoint(checkpoint, to: checkpointURL)
        }

        // Stage 3: CostVolume MVS (Plane-Sweep + 8-path SIMD SGM)
        let stage3PLY = reconDir.appendingPathComponent("stage3_seed_cloud.ply")
        if checkpoint.completedStage < .stage3DenseMVSDone || !FileManager.default.fileExists(atPath: stage3PLY.path) {
            try checkNotCancelledOrSuspended()
            _ = try await preprocessor.runCostVolumeMVS(
                captureDir: inputFramesDirectory,
                frameIndices: keptIndices,
                refinedPoses: refinedPoses,
                landmarks: landmarks,
                outputSeedPLY: stage3PLY
            ) { frac, msg in
                continuation.yield(ReconstructionProgress(
                    fractionCompleted: 0.28 + 0.17 * frac,
                    stage: .denseReconstruction,
                    message: "Stage 3/5：\(msg)"
                ))
            }
            checkpoint.completedStage = .stage3DenseMVSDone
            checkpoint.stage3SeedCloudFile = stage3PLY.lastPathComponent
            saveCheckpoint(checkpoint, to: checkpointURL)
        }

        // Stage 4 & 5: On-Device 3DGS Training + GOF-TSDF Mesh Extraction
        try checkNotCancelledOrSuspended()
        let selectedFrames = keptIndices.compactMap { idx -> KeyframeMeta? in
            idx >= 0 && idx < allFrames.count ? allFrames[idx] : nil
        }

        let pipelineOut = try await gaussianPipeline.trainAndExtractMesh(
            captureDir: inputFramesDirectory,
            frames: selectedFrames,
            refinedPoses: refinedPoses,
            seedCloudPLY: stage3PLY,
            outputDirectory: outputsDir,
            config: trainingConfig,
            memoryTier: memoryTier
        ) { frac, msg in
            let overall = 0.45 + 0.53 * frac
            let stage: ReconstructionStage = frac < 0.85 ? .smoothingIterations : .texturing
            continuation.yield(ReconstructionProgress(
                fractionCompleted: overall,
                stage: stage,
                message: frac < 0.85 ? "Stage 4/5：\(msg)" : "Stage 5/5：\(msg)"
            ))
        }

        // Copy extracted OBJ mesh to requested outputModelURL if caller expects a file there.
        if let extractedOBJ = pipelineOut.meshOBJURL, extractedOBJ != outputModelURL {
            if FileManager.default.fileExists(atPath: outputModelURL.path) {
                try? FileManager.default.removeItem(at: outputModelURL)
            }
            try? FileManager.default.copyItem(at: extractedOBJ, to: outputModelURL)
        }

        checkpoint.completedStage = .stage5MeshExtractionDone
        checkpoint.trainingStepCompleted = pipelineOut.iterationsCompleted
        checkpoint.currentGaussianCount = pipelineOut.gaussianCount
        checkpoint.pauseReason = nil
        saveCheckpoint(checkpoint, to: checkpointURL)

        continuation.yield(ReconstructionProgress(
            fractionCompleted: 1.0,
            stage: .completed,
            message: "重建完成（\(pipelineOut.gaussianCount) 高斯，\(pipelineOut.meshTriangleCount) 网格三角面）",
            outputModelURL: pipelineOut.spzURL
        ))
    }

    private func runVolumetricTSDFFallback(
        projectBundleDir: URL,
        frames: [KeyframeMeta],
        outputModelURL: URL,
        quality: ReconstructionQuality,
        continuation: AsyncThrowingStream<ReconstructionProgress, Error>.Continuation
    ) async throws {
        continuation.yield(ReconstructionProgress(
            fractionCompleted: 0.15,
            stage: .preparing,
            message: "当前设备 GPU 不支持 3DGS SIMD 核，正在启用 3D 体素 TSDF 立体网格重建..."
        ))
        let cloudURL = projectBundleDir.appendingPathComponent("preview_cloud.ply")
        let meshIO = TerrainMeshIO()
        let cloud = try meshIO.readPLY(from: cloudURL)
        guard cloud.vertices.count >= 12 else {
            throw ReconstructionError.insufficientFrames(minimumRequired: 12)
        }

        let voxelSize: Float = quality == .high ? 0.015 : (quality == .standard ? 0.022 : 0.035)
        let tsdf = TSDFFusionEngine(voxelSize: voxelSize, maxChunks: 4096)
        let camPositions: [SIMD3<Float>] = frames.compactMap { kf in
            guard kf.cameraTransform.count == 16 else { return nil }
            return SIMD3<Float>(kf.cameraTransform[12], kf.cameraTransform[13], kf.cameraTransform[14])
        }
        let sampledCams = camPositions.isEmpty ? [SIMD3<Float>(0, 0, 0)] : Array(camPositions.prefix(8))

        // Build synthetic depth-less 3D point splat integration across camera viewpoints for true 3D Surface Nets
        let hasColors = cloud.vertexColors.count == cloud.vertices.count
        var pts3D: [SIMD3<Float>] = []
        pts3D.reserveCapacity(cloud.vertices.count)
        for v in cloud.vertices {
            pts3D.append(SIMD3<Float>(Float(v[0]), Float(v[1]), Float(v[2])))
        }

        for (idx, cam) in sampledCams.enumerated() {
            let w = 64, h = 64
            let fx: Float = 56, fy: Float = 56, cx: Float = 32, cy: Float = 32
            var depths = [Float](repeating: 0, count: w * h)
            var conf = [Float](repeating: 0, count: w * h)
            var rgba = [UInt8](repeating: 0, count: w * h * 4)

            // Look from cam toward centroid of points
            var centroid = SIMD3<Float>(0, 0, 0)
            for p in pts3D { centroid += p }
            centroid /= Float(max(pts3D.count, 1))
            let fwd = simd_normalize(centroid - cam)
            let upRef = abs(fwd.y) < 0.9 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
            let right = simd_normalize(simd_cross(fwd, upRef))
            let up = simd_cross(right, fwd)
            let c2w = simd_float4x4(
                SIMD4<Float>(right, 0),
                SIMD4<Float>(up, 0),
                SIMD4<Float>(-fwd, 0),
                SIMD4<Float>(cam, 1)
            )
            let w2c = c2w.inverse

            for (pi, p) in pts3D.enumerated() {
                let lp = w2c * SIMD4<Float>(p, 1)
                let z = -lp.z
                guard z > 0.15, z < 15.0 else { continue }
                let px = Int((fx * (lp.x / z) + cx).rounded())
                let py = Int((-fy * (lp.y / z) + cy).rounded())
                guard px >= 0, px < w, py >= 0, py < h else { continue }
                let cell = py * w + px
                if depths[cell] == 0 || z < depths[cell] {
                    depths[cell] = z
                    conf[cell] = 0.85
                    let col = hasColors ? cloud.vertexColors[pi] : [UInt8(180), 180, 180]
                    rgba[cell * 4 + 0] = col[0]
                    rgba[cell * 4 + 1] = col[1]
                    rgba[cell * 4 + 2] = col[2]
                    rgba[cell * 4 + 3] = 255
                }
            }

            let input = FusionDepthInput(
                width: w, height: h, depths: depths, confidence: conf, rgbBytes: rgba,
                camToWorld: c2w, fx: fx, fy: fy, cx: cx, cy: cy, isLiDAR: false
            )
            _ = await tsdf.integrate(input, sampleStride: 1, frameBaseWeight: 1.0, preferGPU: false)
            continuation.yield(ReconstructionProgress(
                fractionCompleted: 0.2 + 0.6 * Double(idx + 1) / Double(sampledCams.count),
                stage: .denseReconstruction,
                message: "正在融合 3D 立体体素特征（视角 \(idx + 1)/\(sampledCams.count)）..."
            ))
        }

        let rawMesh = await tsdf.extractFullTerrainMesh(minConfidenceWeight: 0.5)
        let cleaned = MeshPostProcessor.cleanAndSmooth(rawMesh, smoothingIterations: 2, minComponentTriangles: 8)
        try meshIO.writeOBJ(cleaned, to: outputModelURL)
        continuation.yield(ReconstructionProgress(
            fractionCompleted: 1.0,
            stage: .completed,
            message: "3D 立体网格重建完成（\(cleaned.triangles.count) 三角面）",
            outputModelURL: outputModelURL
        ))
    }

    // MARK: - Checkpoint & Utilities

    private func checkNotCancelledOrSuspended() throws {
        if isCancelled || Task.isCancelled {
            throw CancellationError()
        }
        if backgroundSuspended {
            throw ReconstructionError.sessionFailed("应用已切至后台，当前阶段检查点已保存，切回后点击即可续算。")
        }
    }

    private func loadCheckpoint(at url: URL, expectedConfigHash: String) -> JianshanDomain.ReconstructionCheckpoint? {
        guard let data = try? Data(contentsOf: url),
              let ckpt = try? JSONDecoder().decode(JianshanDomain.ReconstructionCheckpoint.self, from: data),
              ckpt.schemaVersion == 3,
              ckpt.configHash == expectedConfigHash else {
            return nil
        }
        return ckpt
    }

    private func saveCheckpoint(_ checkpoint: JianshanDomain.ReconstructionCheckpoint, to url: URL) {
        var copy = checkpoint
        copy.lastSavedAt = Date()
        if let data = try? JSONEncoder().encode(copy) {
            try? data.write(to: url, options: .atomic)
        }
    }

    private func loadAllKeyframes(from captureDir: URL) throws -> [KeyframeMeta] {
        let candidates = [
            captureDir.appendingPathComponent("keyframes.json"),
            captureDir.appendingPathComponent("raw_capture/keyframes.json")
        ]
        for url in candidates where FileManager.default.fileExists(atPath: url.path) {
            return try JSONDecoder().decode([KeyframeMeta].self, from: Data(contentsOf: url))
        }
        throw ReconstructionError.insufficientFrames(minimumRequired: 5)
    }

    private func flat16FromMatrix(_ m: simd_float4x4) -> [Float] {
        [
            m.columns.0.x, m.columns.0.y, m.columns.0.z, m.columns.0.w,
            m.columns.1.x, m.columns.1.y, m.columns.1.z, m.columns.1.w,
            m.columns.2.x, m.columns.2.y, m.columns.2.z, m.columns.2.w,
            m.columns.3.x, m.columns.3.y, m.columns.3.z, m.columns.3.w
        ]
    }

    private func matrixFromFlat16(_ a: [Float]) -> simd_float4x4 {
        guard a.count == 16 else { return matrix_identity_float4x4 }
        return simd_float4x4(
            SIMD4<Float>(a[0], a[1], a[2], a[3]),
            SIMD4<Float>(a[4], a[5], a[6], a[7]),
            SIMD4<Float>(a[8], a[9], a[10], a[11]),
            SIMD4<Float>(a[12], a[13], a[14], a[15])
        )
    }
}

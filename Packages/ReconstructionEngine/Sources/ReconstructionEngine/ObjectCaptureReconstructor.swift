import Foundation
import BackgroundTasks
import simd
import JianshanDomain
import ProjectStorage
#if canImport(RealityKit)
import RealityKit
#endif

/// On-device iOS 17+ 3D spatial reconstructor:
/// - On non-LiDAR devices (primary path): runs **Trajectory-Ordered 3D TSDF Volumetric Fusion**
///   powered by Apple's bundled `DepthAnythingV2SmallF16` (ANE), streaming live camera-pose replay
///   and progressively denser true-color 3D geometry after each keyframe, then extracting a true
///   3D Surface Nets mesh (preserving chairs, desks, walls, overhangs, and terrain).
/// - On LiDAR-equipped Pro devices: can also leverage Apple `PhotogrammetrySession`.
public actor ObjectCaptureReconstructor: TerrainReconstructor {
    public nonisolated let engineName = "见山 3D 空间体素重建引擎"
    public static let backgroundTaskIdentifier = "com.jianshan.reconstruction.processing"

    private static var activeInstance: ObjectCaptureReconstructor?
    private let meshIO = TerrainMeshIO()
    private let sparseMesher = SparseTerrainMeshReconstructor()
    private let depthEstimator = CoreMLDepthEstimator()

    private var activeTask: Task<Void, Never>?
    private var isCancelled = false

    public init() {}

    public static func registerBackgroundTask() {
        BGTaskScheduler.shared.register(forTaskWithIdentifier: backgroundTaskIdentifier, using: nil) { task in
            task.expirationHandler = {
                if let active = activeInstance {
                    Task { await active.cancel() }
                }
                task.setTaskCompleted(success: false)
            }
            Task {
                if let active = activeInstance {
                    await active.awaitCompletion()
                }
                task.setTaskCompleted(success: true)
            }
        }
    }

    public static func scheduleBackgroundProcessing() {
        let request = BGProcessingTaskRequest(identifier: backgroundTaskIdentifier)
        request.requiresExternalPower = false
        request.requiresNetworkConnectivity = false
        try? BGTaskScheduler.shared.submit(request)
    }

    public func awaitCompletion() async {
        await activeTask?.value
    }

    public nonisolated func reconstruct(
        inputFramesDirectory: URL,
        outputModelURL: URL,
        quality: ReconstructionQuality
    ) -> AsyncThrowingStream<ReconstructionProgress, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                await self.runSession(
                    inputFramesDirectory: inputFramesDirectory,
                    outputModelURL: outputModelURL,
                    quality: quality,
                    continuation: continuation
                )
            }
            Task { await self.registerRunningTask(task) }
        }
    }

    private func registerRunningTask(_ task: Task<Void, Never>) {
        self.activeTask = task
        Self.activeInstance = self
    }

    public func cancel() async {
        isCancelled = true
        activeTask?.cancel()
        activeTask = nil
    }

    private func runSession(
        inputFramesDirectory: URL,
        outputModelURL: URL,
        quality: ReconstructionQuality,
        continuation: AsyncThrowingStream<ReconstructionProgress, Error>.Continuation
    ) async {
        isCancelled = false
        let outDir = outputModelURL.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

        if ProcessInfo.processInfo.thermalState == .critical {
            continuation.yield(ReconstructionProgress(
                fractionCompleted: 0,
                stage: .pausedForThermal,
                message: "设备温度过高，已暂停重建以保护硬件。"
            ))
            continuation.finish(throwing: ReconstructionError.thermalShutdown)
            return
        }

        Self.scheduleBackgroundProcessing()

        let bundleURL = inputFramesDirectory.deletingLastPathComponent().deletingLastPathComponent()
        let previewPLY = bundleURL.appendingPathComponent("reconstruction/preview_cloud.ply")
        let keyframes = loadKeyframes(bundleURL: bundleURL)
        let trajectory = keyframes.map(\.cameraTransform)

        // Primary Full-3D Volumetric TSDF Path when ANE DepthAnythingV2SmallF16 + keyframes are available
        if depthEstimator.isModelAvailable, !keyframes.isEmpty, FileManager.default.fileExists(atPath: previewPLY.path) {
            do {
                let rawCloud = try meshIO.readPLY(from: previewPLY)
                let voxelSize: Float
                let sampleStride: Int
                let maxFramesToFuse: Int
                switch quality {
                case .preview:
                    voxelSize = 0.045; sampleStride = 16; maxFramesToFuse = 14
                case .standard:
                    voxelSize = 0.032; sampleStride = 12; maxFramesToFuse = 24
                case .high:
                    voxelSize = 0.022; sampleStride = 8; maxFramesToFuse = 36
                }

                let tsdf = SpatialTSDFVolume(voxelSize: voxelSize)
                let strideStep = max(1, keyframes.count / maxFramesToFuse)
                let selectedIndices = Array(stride(from: 0, to: keyframes.count, by: strideStep))
                let selectedKeyframes = selectedIndices.map { keyframes[$0] }

                continuation.yield(ReconstructionProgress(
                    fractionCompleted: 0.06,
                    stage: .preparing,
                    message: "初始化 3D 投影体素空间（共 \(selectedIndices.count) 个机位）...",
                    cameraTrajectory: trajectory,
                    activeCameraIndex: 0
                ))

                var fusedFrames = 0
                for (stepIdx, kfIdx) in selectedIndices.enumerated() {
                    if isCancelled || Task.isCancelled {
                        continuation.finish()
                        return
                    }
                    let kf = keyframes[kfIdx]
                    let imgURL = inputFramesDirectory.appendingPathComponent(kf.imageFilename)

                    // Frame 2+ locks disparity alignment onto BOTH ARKit sparse anchors and already-fused TSDF surface
                    var anchors = rawCloud.vertices
                    if fusedFrames >= 1 {
                        anchors.append(contentsOf: tsdf.sampleSurfaceAnchors(minWeight: 1.5, maxCount: 600))
                    }

                    if let depthFrame = depthEstimator.predictMetricDepthFrame(
                        imageURL: imgURL,
                        keyframe: kf,
                        anchorPoints: anchors
                    ) {
                        tsdf.integrateDepthMap(depthFrame, sampleStride: max(3, sampleStride / 2), frameWeight: 1.0)
                        fusedFrames += 1
                    }

                    // Stream live colored high-confidence 3D space + active camera cone along the track
                    let frac = 0.08 + 0.68 * (Double(stepIdx + 1) / Double(max(1, selectedIndices.count)))
                    let preview = tsdf.extractColoredPreviewCloud(minConfidenceWeight: fusedFrames >= 3 ? 1.8 : 0.8, maxPoints: 5000)
                    continuation.yield(ReconstructionProgress(
                        fractionCompleted: frac,
                        stage: .denseReconstruction,
                        iterationIndex: stepIdx + 1,
                        totalIterations: selectedIndices.count,
                        message: "投影融合机位 \(stepIdx + 1)/\(selectedIndices.count)（\(tsdf.allocatedVoxelCount) 体素）...",
                        previewMesh: preview.vertices.isEmpty ? nil : preview,
                        cameraTrajectory: trajectory,
                        activeCameraIndex: kfIdx
                    ))
                }

                if fusedFrames > 0 {
                    continuation.yield(ReconstructionProgress(
                        fractionCompleted: 0.80,
                        stage: .smoothingIterations,
                        message: "提取 3D 网格并执行 Taubin 保体积平滑去噪...",
                        cameraTrajectory: trajectory,
                        activeCameraIndex: selectedIndices.last
                    ))

                    let minWeight: Float = fusedFrames >= 5 ? max(2.2, Float(fusedFrames) * 0.18) : 1.0
                    var mesh3D = tsdf.extractSurfaceNetsMesh(minConfidenceWeight: minWeight)
                    if mesh3D.triangles.isEmpty {
                        mesh3D = tsdf.extractSurfaceNetsMesh(minConfidenceWeight: 1.0)
                    }
                    if !mesh3D.triangles.isEmpty {
                        mesh3D = MeshPostProcessor.cleanAndSmooth(mesh3D, smoothingIterations: 6)
                    }

                    if !mesh3D.triangles.isEmpty {
                        continuation.yield(ReconstructionProgress(
                            fractionCompleted: 0.90,
                            stage: .texturing,
                            message: "多视角高清照片 UV 纹理烘焙（2048×2048）...",
                            previewMesh: mesh3D,
                            cameraTrajectory: trajectory,
                            activeCameraIndex: selectedIndices.last
                        ))

                        let texOut = outDir.appendingPathComponent("model_texture.png")
                        let uvOut = outDir.appendingPathComponent("model_uv.bin")
                        _ = MultiViewTextureBaker.bake(
                            mesh: mesh3D,
                            keyframes: selectedKeyframes,
                            framesDirectory: inputFramesDirectory,
                            outputTextureURL: texOut,
                            outputUVURL: uvOut,
                            atlasSize: 2048
                        )

                        let plyOut = outDir.appendingPathComponent("model_raw.ply")
                        let objOut = outDir.appendingPathComponent("model_raw.obj")
                        try meshIO.writePLY(mesh3D, to: plyOut)
                        try meshIO.writeOBJ(mesh3D, to: objOut)

                        continuation.yield(ReconstructionProgress(
                            fractionCompleted: 1.0,
                            stage: .completed,
                            estimatedRemainingSeconds: 0,
                            message: "三维空间重建完成（\(mesh3D.triangles.count) 三角面 · 高清照片贴图）",
                            outputModelURL: plyOut,
                            previewMesh: mesh3D,
                            cameraTrajectory: nil,
                            activeCameraIndex: nil
                        ))
                        continuation.finish()
                        return
                    }
                }
            } catch {
                // Fall through to sparse heightfield fallback if TSDF fails unexpectedly
            }
        }

        // Fallback path when ANE depth model is absent (e.g., Simulator or offline unit test)
        guard FileManager.default.fileExists(atPath: previewPLY.path) else {
            continuation.finish(throwing: ReconstructionError.deviceNotSupported)
            return
        }

        do {
            let rawCloud = try meshIO.readPLY(from: previewPLY)
            let meanGravity = computeMeanGravity(from: keyframes)
            let finalMesh = try sparseMesher.buildTerrainMesh(
                from: rawCloud.vertices,
                colors: rawCloud.vertexColors,
                meanGravity: meanGravity,
                quality: quality,
                onIteration: { step, total, intermediateMesh in
                    let frac = 0.25 + 0.68 * (Double(step) / Double(max(1, total)))
                    continuation.yield(ReconstructionProgress(
                        fractionCompleted: frac,
                        stage: step == 0 ? .denseReconstruction : .smoothingIterations,
                        iterationIndex: step,
                        totalIterations: total,
                        message: step == 0 ? "构建初始网格..." : "表面迭代优化（\(step)/\(total)）...",
                        previewMesh: intermediateMesh,
                        cameraTrajectory: trajectory.isEmpty ? nil : trajectory,
                        activeCameraIndex: min(step, max(0, trajectory.count - 1))
                    ))
                }
            )
            let plyOut = outDir.appendingPathComponent("model_raw.ply")
            let objOut = outDir.appendingPathComponent("model_raw.obj")
            try sparseMesher.writeMesh(finalMesh, plyURL: plyOut, objURL: objOut)

            continuation.yield(ReconstructionProgress(
                fractionCompleted: 1.0,
                stage: .completed,
                estimatedRemainingSeconds: 0,
                message: "三维模型重建完成",
                outputModelURL: plyOut,
                previewMesh: finalMesh
            ))
            continuation.finish()
        } catch {
            continuation.finish(throwing: error)
        }
    }

    private func loadKeyframes(bundleURL: URL) -> [KeyframeMeta] {
        let posesURL = bundleURL.appendingPathComponent("raw_capture/poses.jsonl")
        guard let content = try? String(contentsOf: posesURL, encoding: .utf8) else { return [] }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return content.components(separatedBy: .newlines).compactMap { line in
            guard !line.isEmpty, let data = line.data(using: .utf8) else { return nil }
            return try? decoder.decode(KeyframeMeta.self, from: data)
        }
    }

    private func computeMeanGravity(from keyframes: [KeyframeMeta]) -> SIMD3<Float> {
        var sum = SIMD3<Float>(0, 0, 0)
        var count = 0
        for kf in keyframes where kf.gravityVector.count == 3 {
            sum += SIMD3<Float>(kf.gravityVector[0], kf.gravityVector[1], kf.gravityVector[2])
            count += 1
        }
        return count > 0 ? sum / Float(count) : SIMD3<Float>(0, -1, 0)
    }
}

/// Real HTTP URLSession client for offloading large-area reconstruction to a Mac/Cloud COLMAP server.
public actor CloudCOLMAPReconstructor: TerrainReconstructor {
    public nonisolated let engineName = "云端 COLMAP 引擎"
    private let endpointURL: URL?
    private let session: URLSession
    private var activeJobID: String?
    private var isCancelled = false

    private struct CreateJobResponse: Decodable { let job_id: String }
    private struct JobStatusResponse: Decodable {
        let status: String
        let progress: Double
        let message: String?
        let model_url: String?
    }

    public init(endpointURL: URL? = nil, session: URLSession = .shared) {
        self.endpointURL = endpointURL
        self.session = session
    }

    public nonisolated func reconstruct(
        inputFramesDirectory: URL,
        outputModelURL: URL,
        quality: ReconstructionQuality
    ) -> AsyncThrowingStream<ReconstructionProgress, Error> {
        AsyncThrowingStream { continuation in
            Task {
                await self.runCloudJob(
                    inputFramesDirectory: inputFramesDirectory,
                    outputModelURL: outputModelURL,
                    quality: quality,
                    continuation: continuation
                )
            }
        }
    }

    public func cancel() async {
        isCancelled = true
        guard let base = endpointURL, let jobID = activeJobID else { return }
        var req = URLRequest(url: base.appendingPathComponent("v1/reconstruct/\(jobID)"))
        req.httpMethod = "DELETE"
        _ = try? await session.data(for: req)
        activeJobID = nil
    }

    private func runCloudJob(
        inputFramesDirectory: URL,
        outputModelURL: URL,
        quality: ReconstructionQuality,
        continuation: AsyncThrowingStream<ReconstructionProgress, Error>.Continuation
    ) async {
        isCancelled = false
        guard let base = endpointURL else {
            continuation.finish(throwing: ReconstructionError.cloudEndpointNotConfigured)
            return
        }
        do {
            let frames = try FileManager.default.contentsOfDirectory(
                at: inputFramesDirectory,
                includingPropertiesForKeys: nil
            ).sorted { $0.lastPathComponent < $1.lastPathComponent }
            guard !frames.isEmpty else {
                continuation.finish(throwing: ReconstructionError.insufficientFrames(minimumRequired: 12))
                return
            }
            continuation.yield(ReconstructionProgress(fractionCompleted: 0.05, stage: .preparing, message: "正在上传 \(frames.count) 张关键帧至云端 COLMAP..."))

            let boundary = "Boundary-\(UUID().uuidString)"
            var request = URLRequest(url: base.appendingPathComponent("v1/reconstruct"))
            request.httpMethod = "POST"
            request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

            var body = Data()
            body.append("--\(boundary)\r\nContent-Disposition: form-data; name=\"quality\"\r\n\r\n\(quality.rawValue)\r\n".data(using: .utf8)!)
            for fileURL in frames {
                if let fileData = try? Data(contentsOf: fileURL) {
                    body.append("--\(boundary)\r\nContent-Disposition: form-data; name=\"frames\"; filename=\"\(fileURL.lastPathComponent)\"\r\nContent-Type: application/octet-stream\r\n\r\n".data(using: .utf8)!)
                    body.append(fileData)
                    body.append("\r\n".data(using: .utf8)!)
                }
            }
            let posesURL = inputFramesDirectory.deletingLastPathComponent().appendingPathComponent("poses.jsonl")
            if let posesData = try? Data(contentsOf: posesURL) {
                body.append("--\(boundary)\r\nContent-Disposition: form-data; name=\"poses\"; filename=\"poses.jsonl\"\r\nContent-Type: application/x-ndjson\r\n\r\n".data(using: .utf8)!)
                body.append(posesData)
                body.append("\r\n".data(using: .utf8)!)
            }
            body.append("--\(boundary)--\r\n".data(using: .utf8)!)

            let (respData, resp) = try await session.upload(for: request, from: body)
            guard let http = resp as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
                throw ReconstructionError.sessionFailed("云端上传失败（HTTP 状态异常）")
            }
            let created = try JSONDecoder().decode(CreateJobResponse.self, from: respData)
            self.activeJobID = created.job_id

            let statusURL = base.appendingPathComponent("v1/reconstruct/\(created.job_id)")
            while !isCancelled && !Task.isCancelled {
                try await Task.sleep(nanoseconds: 2_000_000_000)
                let (sData, _) = try await session.data(from: statusURL)
                let status = try JSONDecoder().decode(JobStatusResponse.self, from: sData)
                if status.status == "failed" {
                    throw ReconstructionError.sessionFailed(status.message ?? "云端计算失败")
                }
                let stage: ReconstructionStage = status.progress < 0.4 ? .matchingFeatures : (status.progress < 0.85 ? .denseReconstruction : .texturing)
                continuation.yield(ReconstructionProgress(
                    fractionCompleted: min(0.98, max(0.1, status.progress)),
                    stage: stage,
                    message: status.message ?? "云端 COLMAP 重建中 (\(Int(status.progress * 100))%)"
                ))
                if status.status == "completed", let modelStr = status.model_url, let downloadURL = URL(string: modelStr) {
                    let (tempURL, _) = try await session.download(from: downloadURL)
                    try? FileManager.default.removeItem(at: outputModelURL)
                    try FileManager.default.moveItem(at: tempURL, to: outputModelURL)
                    self.activeJobID = nil
                    continuation.yield(ReconstructionProgress(
                        fractionCompleted: 1.0,
                        stage: .completed,
                        estimatedRemainingSeconds: 0,
                        message: "云端模型下载完成",
                        outputModelURL: outputModelURL
                    ))
                    continuation.finish()
                    return
                }
            }
            continuation.finish()
        } catch {
            self.activeJobID = nil
            continuation.finish(throwing: error)
        }
    }
}

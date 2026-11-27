import Foundation
import BackgroundTasks
import simd
import JianshanDomain
import ProjectStorage
#if canImport(RealityKit)
import RealityKit
#endif

/// On-device iOS 17+ PhotogrammetrySession reconstructor with sequential sample ordering,
/// live thermal state monitoring, real BGProcessingTask expiration handling, and automatic
/// fallback to `SparseTerrainMeshReconstructor` (real IMU-leveled triangulation from `preview_cloud.ply`)
/// on devices where Apple's PhotogrammetrySession is unavailable.
public actor ObjectCaptureReconstructor: TerrainReconstructor {
    public nonisolated let engineName = "Apple Object Capture / 端侧地形重建"
    public static let backgroundTaskIdentifier = "com.jianshan.reconstruction.processing"

    private static var activeInstance: ObjectCaptureReconstructor?
    private let meshIO = TerrainMeshIO()
    private let sparseMesher = SparseTerrainMeshReconstructor()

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
        try? FileManager.default.createDirectory(
            at: outputModelURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )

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

        #if canImport(RealityKit) && !targetEnvironment(simulator)
        let frameFiles = (try? FileManager.default.contentsOfDirectory(at: inputFramesDirectory, includingPropertiesForKeys: nil)) ?? []
        if #available(iOS 17.0, *), PhotogrammetrySession.isSupported, frameFiles.count >= 12 {
            do {
                var config = PhotogrammetrySession.Configuration()
                config.sampleOrdering = .sequential
                config.featureSensitivity = .high

                let session = try PhotogrammetrySession(input: inputFramesDirectory, configuration: config)
                // iOS 只暴露 `.reduced` 一档；`.preview/.medium/.full/.raw` 是 macOS 专属，
                // 在 iOS SDK 中不存在（写 .medium/.full 会直接编译失败）。
                // Apple 文档：On iOS, only one detail level – .reduced – is currently supported.
                // 三档质量差异由稀疏点云回退路径的网格分辨率体现。
                let detail: PhotogrammetrySession.Request.Detail = .reduced

                try session.process(requests: [.modelFile(url: outputModelURL, detail: detail)])

                for try await output in session.outputs {
                    if isCancelled || Task.isCancelled {
                        session.cancel()
                        continuation.yield(ReconstructionProgress(fractionCompleted: 0, stage: .cancelled, message: "用户已取消重建"))
                        continuation.finish()
                        return
                    }

                    if ProcessInfo.processInfo.thermalState == .critical {
                        session.cancel()
                        continuation.finish(throwing: ReconstructionError.thermalShutdown)
                        return
                    }

                    switch output {
                    case .requestProgress(_, let fraction):
                        let stage: ReconstructionStage = fraction < 0.35 ? .matchingFeatures : (fraction < 0.8 ? .denseReconstruction : .texturing)
                        continuation.yield(ReconstructionProgress(
                            fractionCompleted: fraction,
                            stage: stage,
                            estimatedRemainingSeconds: max(5, (1.0 - fraction) * 180.0),
                            message: "正在端侧重建地形网格 (\(Int(fraction * 100))%)"
                        ))
                    case .requestComplete(_, _):
                        continuation.yield(ReconstructionProgress(
                            fractionCompleted: 1.0,
                            stage: .completed,
                            estimatedRemainingSeconds: 0,
                            message: "三维地形模型重建完成",
                            outputModelURL: outputModelURL
                        ))
                        continuation.finish()
                        return
                    case .requestError(_, let error):
                        continuation.finish(throwing: ReconstructionError.sessionFailed(error.localizedDescription))
                        return
                    case .processingComplete:
                        continuation.finish()
                        return
                    default:
                        break
                    }
                }
            } catch {
                continuation.finish(throwing: ReconstructionError.sessionFailed(error.localizedDescription))
            }
            return
        }
        #endif

        // Real deterministic fallback: reconstruct a triangulated 2.5D terrain mesh from `preview_cloud.ply` + IMU gravity
        let bundleURL = inputFramesDirectory.deletingLastPathComponent().deletingLastPathComponent()
        let previewPLY = bundleURL.appendingPathComponent("reconstruction/preview_cloud.ply")
        guard FileManager.default.fileExists(atPath: previewPLY.path) else {
            continuation.finish(throwing: ReconstructionError.deviceNotSupported)
            return
        }

        do {
            continuation.yield(ReconstructionProgress(fractionCompleted: 0.25, stage: .preparing, message: "读取稀疏点云与 IMU 重力姿态..."))
            let rawCloud = try meshIO.readPLY(from: previewPLY)
            let meanGravity = loadMeanGravity(bundleURL: bundleURL)

            continuation.yield(ReconstructionProgress(fractionCompleted: 0.65, stage: .denseReconstruction, message: "正在执行重力自动拉平与地形三角网构建..."))
            let mesh = try sparseMesher.buildTerrainMesh(from: rawCloud.vertices, meanGravity: meanGravity, quality: quality)

            let outDir = outputModelURL.deletingLastPathComponent()
            let plyOut = outDir.appendingPathComponent("model_raw.ply")
            let objOut = outDir.appendingPathComponent("model_raw.obj")
            try sparseMesher.writeMesh(mesh, plyURL: plyOut, objURL: objOut)

            continuation.yield(ReconstructionProgress(
                fractionCompleted: 1.0,
                stage: .completed,
                estimatedRemainingSeconds: 0,
                message: "端侧稀疏点云地形网格构建完成（\(mesh.vertices.count) 顶点，\(mesh.triangles.count) 三角面）",
                outputModelURL: objOut
            ))
            continuation.finish()
        } catch {
            continuation.finish(throwing: error)
        }
    }

    private func loadMeanGravity(bundleURL: URL) -> SIMD3<Float> {
        let posesURL = bundleURL.appendingPathComponent("raw_capture/poses.jsonl")
        guard let content = try? String(contentsOf: posesURL, encoding: .utf8) else {
            return SIMD3<Float>(0, -1, 0)
        }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        var sum = SIMD3<Float>(0, 0, 0)
        var count = 0
        for line in content.components(separatedBy: .newlines) where !line.isEmpty {
            if let data = line.data(using: .utf8),
               let meta = try? decoder.decode(KeyframeMeta.self, from: data),
               meta.gravityVector.count == 3 {
                sum += SIMD3<Float>(meta.gravityVector[0], meta.gravityVector[1], meta.gravityVector[2])
                count += 1
            }
        }
        return count > 0 ? sum / Float(count) : SIMD3<Float>(0, -1, 0)
    }
}

/// Real HTTP URLSession client for offloading large-area terrain reconstruction to a Mac/Cloud COLMAP server.
/// API Contract:
///   POST   {endpoint}/v1/reconstruct         (multipart/form-data: quality + frames[] + poses.jsonl) -> { "job_id": "..." }
///   GET    {endpoint}/v1/reconstruct/{id}    -> { "status": "running|completed|failed", "progress": 0.5, "message": "...", "model_url": "..." }
///   DELETE {endpoint}/v1/reconstruct/{id}    -> cancel job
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

            continuation.yield(ReconstructionProgress(fractionCompleted: 0.05, stage: .preparing, message: "正在打包并上传 \(frames.count) 张关键帧至云端 COLMAP..."))

            let boundary = "Boundary-\(UUID().uuidString)"
            var request = URLRequest(url: base.appendingPathComponent("v1/reconstruct"))
            request.httpMethod = "POST"
            request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

            var body = Data()
            func appendField(name: String, value: String) {
                body.append("--\(boundary)\r\n".data(using: .utf8)!)
                body.append("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n".data(using: .utf8)!)
                body.append("\(value)\r\n".data(using: .utf8)!)
            }
            appendField(name: "quality", value: quality.rawValue)

            for fileURL in frames {
                if let fileData = try? Data(contentsOf: fileURL) {
                    body.append("--\(boundary)\r\n".data(using: .utf8)!)
                    body.append("Content-Disposition: form-data; name=\"frames\"; filename=\"\(fileURL.lastPathComponent)\"\r\n".data(using: .utf8)!)
                    body.append("Content-Type: application/octet-stream\r\n\r\n".data(using: .utf8)!)
                    body.append(fileData)
                    body.append("\r\n".data(using: .utf8)!)
                }
            }
            let posesURL = inputFramesDirectory.deletingLastPathComponent().appendingPathComponent("poses.jsonl")
            if let posesData = try? Data(contentsOf: posesURL) {
                body.append("--\(boundary)\r\n".data(using: .utf8)!)
                body.append("Content-Disposition: form-data; name=\"poses\"; filename=\"poses.jsonl\"\r\n".data(using: .utf8)!)
                body.append("Content-Type: application/x-ndjson\r\n\r\n".data(using: .utf8)!)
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

            // Poll job status until completed or cancelled
            let statusURL = base.appendingPathComponent("v1/reconstruct/\(created.job_id)")
            while !isCancelled && !Task.isCancelled {
                try await Task.sleep(nanoseconds: 2_000_000_000)
                let (sData, _) = try await session.data(from: statusURL)
                let status = try JSONDecoder().decode(JobStatusResponse.self, from: sData)

                if status.status == "failed" {
                    throw ReconstructionError.sessionFailed(status.message ?? "云端 COLMAP 计算失败")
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

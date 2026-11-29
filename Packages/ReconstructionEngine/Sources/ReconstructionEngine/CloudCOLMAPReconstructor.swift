import Foundation
import JianshanDomain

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
            let rawDir = inputFramesDirectory.deletingLastPathComponent()
            for extra in ["poses.jsonl", "scale_priors.bin"] {
                let extraURL = rawDir.appendingPathComponent(extra)
                if let extraData = try? Data(contentsOf: extraURL) {
                    body.append("--\(boundary)\r\nContent-Disposition: form-data; name=\"\(extra)\"; filename=\"\(extra)\"\r\nContent-Type: application/octet-stream\r\n\r\n".data(using: .utf8)!)
                    body.append(extraData)
                    body.append("\r\n".data(using: .utf8)!)
                }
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

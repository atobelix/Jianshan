import Foundation
import CoreGraphics
import ImageIO
import simd
import JianshanDomain
import ProjectStorage
import SpatialFusionCore
import DepthKit

/// On-device iOS 17+ 3D spatial reconstructor (RFC v2.0 §4.2, §5.2–5.4):
/// - Foreground keep-awake + closed-loop predictive `ThermalPacingScheduler` + stage checkpoints (zero illegal background Metal).
/// - Stage 1 (`DepthKit`): Reuses cached Float16 keyframe disparity (or runs orientation-corrected ANE inference)
///   and solves global nonlinear LM scale locking over `scale_priors.bin` (zero TSDF self-bootstrap).
/// - Stage 2 (`DepthKit`): Narrow-band VIO-baseline multi-view photometric refinement (±12%, 16 hypotheses) + 5x5 flying-pixel erosion.
/// - Stage 3 (`SpatialFusionCore`): Unified 12B chunk-hashed Metal/CPU TSDF (ray-distance SDF, depth-adaptive truncation,
///   high-confidence low-weight carving) -> global Surface Nets -> boundary/crease-constrained QEM decimation.
/// - Stage 4 (`DecoupledTextureBaker`): Uniform-density connected chart UV (4096^2) + Z-buffer occlusion + linear-space harmonization + OBJ/MTL.
public actor ObjectCaptureReconstructor: TerrainReconstructor {
    public nonisolated let engineName = "见山 v0.1.0 空间体素重建引擎"
    public static let backgroundTaskIdentifier = "com.jianshan.reconstruction.processing"

    private let meshIO = TerrainMeshIO()
    private let sparseMesher = SparseTerrainMeshReconstructor()
    private let depthEstimator = OrientedDepthEstimator()
    private let photoRefiner = MultiViewPhotometricRefiner()
    private let thermalPacer = ThermalPacingScheduler()

    private var activeTask: Task<Void, Never>?
    private var isCancelled = false

    public init() {}

    /// Kept as a no-op registration hook for App startup compatibility (Review R6: GPU reconstruction runs foreground-only).
    public static func registerBackgroundTask() {}

    public func cancel() async {
        isCancelled = true
        activeTask?.cancel()
        activeTask = nil
        await thermalPacer.endForegroundSession()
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

        await thermalPacer.beginForegroundSession()
        defer { Task { await self.thermalPacer.endForegroundSession() } }

        let bundleURL = inputFramesDirectory.deletingLastPathComponent().deletingLastPathComponent()
        let previewPLY = bundleURL.appendingPathComponent("reconstruction/preview_cloud.ply")
        let depthsDir = bundleURL.appendingPathComponent("raw_capture/depths", isDirectory: true)
        let keyframes = loadKeyframes(bundleURL: bundleURL)
        let trajectory = keyframes.map(\.cameraTransform)

        if depthEstimator.isModelAvailable, !keyframes.isEmpty {
            do {
                let voxelSize: Float
                let maxFrames: Int
                let targetTris: Int
                let atlasSize: Int
                switch quality {
                case .preview:
                    voxelSize = 0.030; maxFrames = 18; targetTris = 12_000; atlasSize = 2048
                case .standard:
                    voxelSize = 0.020; maxFrames = 36; targetTris = 25_000; atlasSize = 4096
                case .high:
                    voxelSize = 0.015; maxFrames = 56; targetTris = 45_000; atlasSize = 4096
                }

                let strideStep = max(1, keyframes.count / maxFrames)
                let selectedIndices = Array(stride(from: 0, to: keyframes.count, by: strideStep))
                let selectedKeyframes = selectedIndices.map { keyframes[$0] }

                // Check for resumable Stage 3 or Stage 1 checkpoint artifact (Review A1)
                let existingCheckpoint = await thermalPacer.loadCheckpoint(
                    in: outDir,
                    expectedQuality: quality.rawValue,
                    expectedKeyframeCount: keyframes.count
                )
                var resumedMesh3D: TerrainMesh?
                var resumedConfidenceTier: ScaleConfidenceTier?
                if let cp = existingCheckpoint, cp.stage == .stage3MeshExtracted,
                   let meshFile = cp.stage3MeshFilename {
                    let stage3URL = outDir.appendingPathComponent(meshFile)
                    if let loaded = try? meshIO.readPLY(from: stage3URL), !loaded.triangles.isEmpty {
                        resumedMesh3D = loaded
                        if let s1File = cp.stage1ArtifactFilename,
                           let s1 = await thermalPacer.loadStage1Artifact(in: outDir, filename: s1File) {
                            resumedConfidenceTier = s1.confidenceTier
                        }
                        JianshanLog.reconstruction.info("Resumed reconstruction directly from Stage 3 checkpoint (\(loaded.triangles.count) tris)")
                    }
                }

                var mesh3D: TerrainMesh
                var finalTier: ScaleConfidenceTier = resumedConfidenceTier ?? .tierB

                if let readyMesh = resumedMesh3D {
                    mesh3D = readyMesh
                } else {
                    // Load v2 scale_priors.bin (or synthesize from v1 preview_cloud.ply for backward compatibility)
                    var priors = loadScalePriors(bundleURL: bundleURL)
                    if priors.anchors.isEmpty, FileManager.default.fileExists(atPath: previewPLY.path),
                       let rawCloud = try? meshIO.readPLY(from: previewPLY) {
                        let fallbackAnchors = rawCloud.vertices.enumerated().map { idx, v in
                            ScalePriorAnchor(
                                id: UInt64(idx), position: v,
                                color: idx < rawCloud.vertexColors.count ? rawCloud.vertexColors[idx] : [150, 154, 150],
                                observations: 5, stdDevMeters: 0.03, maxBaselineMeters: 0.15, weight: 0.6
                            )
                        }
                        priors = ScalePriorBundle(schemaVersion: 1, anchors: fallbackAnchors)
                    }

                    continuation.yield(ReconstructionProgress(
                        fractionCompleted: 0.05,
                        stage: .preparing,
                        message: "Stage 1：加载/推理方向校正深度（共 \(selectedKeyframes.count) 个机位，保持屏幕常亮）...",
                        cameraTrajectory: trajectory,
                        activeCameraIndex: 0
                    ))

                    // Stage 1: Orientation-corrected disparity inference (reusing live cache when present)
                    var scaleInputs: [ScaleLockFrameInput] = []
                    var decodedViews: [(luma: [Float], rgba: [UInt8])] = []
                    scaleInputs.reserveCapacity(selectedKeyframes.count)
                    decodedViews.reserveCapacity(selectedKeyframes.count)

                    for (stepIdx, kf) in selectedKeyframes.enumerated() {
                        if isCancelled || Task.isCancelled { continuation.finish(); return }
                        await thermalPacer.waitUntilActiveIfSuspended()
                        let stepStart = Date()
                        let imgURL = inputFramesDirectory.appendingPathComponent(kf.imageFilename)
                        let cacheURL = kf.depthCacheFilename.map { depthsDir.appendingPathComponent($0) }
                            ?? depthsDir.appendingPathComponent(String(format: "%04d_disp.f16", kf.index))
                        let orientCode = kf.captureOrientationCode ?? 0

                        if let disp = depthEstimator.estimateDisparity(imageURL: imgURL, orientationCode: orientCode, cacheURL: cacheURL),
                           kf.cameraTransform.count == 16, kf.intrinsics.count == 9 {
                            let c2w = make4x4(kf.cameraTransform)
                            let intr = make3x3(kf.intrinsics)
                            scaleInputs.append(ScaleLockFrameInput(frameIndex: kf.index, disparity: disp, camToWorld: c2w, intrinsics: intr))
                            let (luma, rgba) = decodeScaledLumaAndRGBA(url: imgURL, width: disp.width, height: disp.height)
                            decodedViews.append((luma, rgba))
                        }

                        let pace = await thermalPacer.paceAfterStep(durationSeconds: Date().timeIntervalSince(stepStart))
                        if pace.shouldPauseCritical {
                            continuation.finish(throwing: ReconstructionError.thermalShutdown)
                            return
                        }
                        let frac = 0.06 + 0.24 * (Double(stepIdx + 1) / Double(max(1, selectedKeyframes.count)))
                        continuation.yield(ReconstructionProgress(
                            fractionCompleted: frac,
                            stage: .preparing,
                            message: pace.isThrottling ? "智能温控稳态推理 \(stepIdx + 1)/\(selectedKeyframes.count)..." : "准备关键帧深度 \(stepIdx + 1)/\(selectedKeyframes.count)...",
                            cameraTrajectory: trajectory,
                            activeCameraIndex: selectedIndices[stepIdx]
                        ))
                    }

                    guard !scaleInputs.isEmpty else {
                        throw ReconstructionError.insufficientFrames(minimumRequired: 3)
                    }

                    // Stage 1B: Reuse Stage 1 checkpoint params if matching, else run nonlinear LM scale lock
                    let scaleParams: [(alpha: Double, beta: Double)]
                    if let cp = existingCheckpoint,
                       let s1File = cp.stage1ArtifactFilename,
                       let s1 = await thermalPacer.loadStage1Artifact(in: outDir, filename: s1File),
                       s1.frameIndices == scaleInputs.map(\.frameIndex),
                       s1.alphas.count == scaleInputs.count, s1.betas.count == scaleInputs.count {
                        scaleParams = zip(s1.alphas, s1.betas).map { ($0, $1) }
                        finalTier = s1.confidenceTier
                        JianshanLog.reconstruction.info("Resumed Stage 1 locked scale parameters from checkpoint")
                    } else {
                        let scaleSol = MetricScaleLockSolver.solveGlobal(frames: scaleInputs, priors: priors)
                        writeDiagnosticCSV(scaleSol.diagnosticCSV, to: bundleURL)
                        scaleParams = scaleSol.params
                        finalTier = scaleSol.confidenceTier
                        let s1Artifact = Stage1CheckpointArtifact(
                            qualityRaw: quality.rawValue,
                            frameIndices: scaleInputs.map(\.frameIndex),
                            alphas: scaleSol.params.map(\.alpha),
                            betas: scaleSol.params.map(\.beta),
                            confidenceTier: scaleSol.confidenceTier,
                            verificationRMSMeters: scaleSol.verificationRMSMeters,
                            savedAt: Date()
                        )
                        await thermalPacer.saveStage1Artifact(s1Artifact, keyframeCount: keyframes.count, in: outDir)
                        JianshanLog.reconstruction.info("ScaleLock tier=\(scaleSol.confidenceTier.rawValue, privacy: .public) rms=\(scaleSol.verificationRMSMeters)m LM=\(scaleSol.lmIterations)")
                    }

                    // Build PhotometricViews from Stage 1 locked metric depth
                    var photoViews: [PhotometricView] = []
                    photoViews.reserveCapacity(scaleInputs.count)
                    for k in scaleInputs.indices {
                        let inp = scaleInputs[k]
                        let (a, b) = scaleParams[k]
                        var priorZ = [Float](repeating: 0, count: inp.disparity.values.count)
                        for i in priorZ.indices {
                            let d = Double(inp.disparity.values[i])
                            guard d.isFinite && d > 1e-4 else { continue }
                            let invZ = a * d + b
                            if invZ > 0.13 && invZ < 4.5 {
                                priorZ[i] = Float(1.0 / invZ)
                            }
                        }
                        photoViews.append(PhotometricView(
                            width: inp.disparity.width, height: inp.disparity.height,
                            luma: decodedViews[k].luma, priorDepth: priorZ,
                            camToWorld: inp.camToWorld, fx: inp.fx, fy: inp.fy, cx: inp.cx, cy: inp.cy
                        ))
                    }

                    // Stage 2 + Stage 3: Narrow-Band Multi-View Photometric Refinement + Unified SpatialFusionCore TSDF
                    let fusion = TSDFFusionEngine(voxelSize: voxelSize, maxChunks: 24_000)
                    for k in photoViews.indices {
                        if isCancelled || Task.isCancelled { continuation.finish(); return }
                        await thermalPacer.waitUntilActiveIfSuspended()
                        let stepStart = Date()

                        let nbIndices = [k - 2, k - 1, k + 1, k + 2].filter { $0 >= 0 && $0 < photoViews.count && $0 != k }
                        let neighbors = nbIndices.map { photoViews[$0] }
                        let refined = photoRefiner.refine(reference: photoViews[k], neighbors: neighbors, preferGPU: true)

                        let fusionInput = FusionDepthInput(
                            width: refined.width, height: refined.height,
                            depths: refined.refinedDepth, confidence: refined.confidence,
                            rgbBytes: decodedViews[k].rgba,
                            camToWorld: photoViews[k].camToWorld,
                            fx: photoViews[k].fx, fy: photoViews[k].fy, cx: photoViews[k].cx, cy: photoViews[k].cy,
                            isLiDAR: priors.hasLiDARDepth
                        )
                        let activeChunks = await fusion.integrate(fusionInput, sampleStride: 2, frameBaseWeight: 1.0, preferGPU: true)
                        let pace = await thermalPacer.paceAfterStep(durationSeconds: Date().timeIntervalSince(stepStart))
                        if pace.shouldPauseCritical {
                            continuation.finish(throwing: ReconstructionError.thermalShutdown)
                            return
                        }

                        // Show real growing 3D triangulated mesh during reconstruction (every 2 frames, never paper-thin dots)
                        var livePreviewMesh: TerrainMesh? = nil
                        if k == 0 || k == photoViews.count - 1 || k % 2 == 1 {
                            let snap = await fusion.extractIncrementalLiveSnapshot(minConfidenceWeight: k >= 4 ? 0.85 : 0.45)
                            if snap.indices.count >= 3 {
                                let pVerts = snap.positions.map { [Double($0.x), Double($0.y), Double($0.z)] }
                                let pCols = snap.colors.map { [$0.x, $0.y, $0.z] }
                                let maxPreviewTris = 28_000
                                let totalTris = snap.indices.count / 3
                                let triStep = max(1, totalTris / maxPreviewTris)
                                var pTris: [(Int, Int, Int)] = []
                                pTris.reserveCapacity(min(totalTris, maxPreviewTris))
                                for ti in stride(from: 0, to: totalTris, by: triStep) {
                                    let base = ti * 3
                                    pTris.append((Int(snap.indices[base]), Int(snap.indices[base + 1]), Int(snap.indices[base + 2])))
                                }
                                livePreviewMesh = TerrainMesh(vertices: pVerts, triangles: pTris, vertexColors: pCols)
                            }
                        }
                        let frac = 0.32 + 0.46 * (Double(k + 1) / Double(max(1, photoViews.count)))
                        continuation.yield(ReconstructionProgress(
                            fractionCompleted: frac,
                            stage: .denseReconstruction,
                            iterationIndex: k + 1,
                            totalIterations: photoViews.count,
                            message: "光度精修与体素融合 \(k + 1)/\(photoViews.count)（\(activeChunks) 活跃块）...",
                            previewMesh: livePreviewMesh,
                            cameraTrajectory: trajectory,
                            activeCameraIndex: selectedIndices[k]
                        ))
                    }

                    // Stage 3B: Full Surface Nets extraction + Crease-Preserving Taubin + Boundary-Constrained QEM
                    await thermalPacer.waitUntilActiveIfSuspended()
                    continuation.yield(ReconstructionProgress(
                        fractionCompleted: 0.80,
                        stage: .smoothingIterations,
                        message: "提取流形网格并执行保锐边 Taubin + QEM 简化...",
                        cameraTrajectory: trajectory,
                        activeCameraIndex: selectedIndices.last
                    ))
                    let minW: Float = photoViews.count >= 5 ? min(1.8, max(1.0, Float(photoViews.count) * 0.05)) : 0.6
                    var extracted = await fusion.extractFullTerrainMesh(minConfidenceWeight: minW)
                    if extracted.triangles.isEmpty {
                        extracted = await fusion.extractFullTerrainMesh(minConfidenceWeight: 0.45)
                    }
                    await fusion.reset()
                    if !extracted.triangles.isEmpty {
                        extracted = MeshPostProcessor.cleanAndSmooth(extracted, smoothingIterations: 5, targetTriangles: targetTris)
                        // Persist Stage 3 mesh checkpoint before entering Stage 4 texturing
                        let s3File = "model_stage3_raw.ply"
                        try? meshIO.writePLY(extracted, to: outDir.appendingPathComponent(s3File))
                        await thermalPacer.saveStage3Checkpoint(qualityRaw: quality.rawValue, keyframeCount: keyframes.count, meshFilename: s3File, in: outDir)
                    }
                    mesh3D = extracted
                }

                if !mesh3D.triangles.isEmpty {
                    await thermalPacer.waitUntilActiveIfSuspended()
                    // Stage 4: Decoupled Uniform-Density Chart Texture Baking (4096^2 + Z-Buffer + Linear Harmonization)
                    continuation.yield(ReconstructionProgress(
                        fractionCompleted: 0.89,
                        stage: .texturing,
                        message: "解耦式高清照片纹理烘焙（\(atlasSize)×\(atlasSize) · 线性光均衡）...",
                        previewMesh: mesh3D,
                        cameraTrajectory: trajectory,
                        activeCameraIndex: selectedIndices.last
                    ))

                    let texOut = outDir.appendingPathComponent("model_texture.png")
                    let uvOut = outDir.appendingPathComponent("model_uv.bin")
                    let baked = DecoupledTextureBaker.bake(
                        mesh: mesh3D,
                        keyframes: selectedKeyframes,
                        framesDirectory: inputFramesDirectory,
                        outputTextureURL: texOut,
                        outputUVURL: uvOut,
                        atlasSize: atlasSize
                    )

                    let plyOut = outDir.appendingPathComponent("model_raw.ply")
                    let objOut = outDir.appendingPathComponent("model_raw.obj")
                    try meshIO.writePLY(mesh3D, to: plyOut)
                    try meshIO.writeOBJ(mesh3D, to: objOut, perTriangleUVs: baked?.perTriangleUVs, textureFilename: baked != nil ? "model_texture.png" : nil)
                    await thermalPacer.clearCheckpoints(in: outDir)

                    continuation.yield(ReconstructionProgress(
                        fractionCompleted: 1.0,
                        stage: .completed,
                        estimatedRemainingSeconds: 0,
                        message: "三维空间重建完成（\(mesh3D.triangles.count) 面 · \(finalTier.displayBadge)）",
                        outputModelURL: plyOut,
                        previewMesh: mesh3D,
                        cameraTrajectory: nil,
                        activeCameraIndex: nil
                    ))
                    continuation.finish()
                    return
                }
            } catch {
                JianshanLog.reconstruction.error("v2.0 pipeline fallback triggered: \(error.localizedDescription, privacy: .public)")
            }
        }

        // Fallback path when ANE depth model is absent (Simulator or offline unit test)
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

    private func loadScalePriors(bundleURL: URL) -> ScalePriorBundle {
        let url = bundleURL.appendingPathComponent("raw_capture/scale_priors.bin")
        guard let data = try? Data(contentsOf: url) else { return ScalePriorBundle(schemaVersion: 1) }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return (try? decoder.decode(ScalePriorBundle.self, from: data)) ?? ScalePriorBundle(schemaVersion: 1)
    }

    private func writeDiagnosticCSV(_ csv: String, to bundleURL: URL) {
        let diagDir = bundleURL.appendingPathComponent("reconstruction/diagnostics", isDirectory: true)
        try? FileManager.default.createDirectory(at: diagDir, withIntermediateDirectories: true)
        try? csv.write(to: diagDir.appendingPathComponent("scale_lock_diagnostics.csv"), atomically: true, encoding: .utf8)
    }

    private func decodeScaledLumaAndRGBA(url: URL, width: Int, height: Int) -> ([Float], [UInt8]) {
        let count = width * height
        var rgba = [UInt8](repeating: 150, count: count * 4)
        var luma = [Float](repeating: 0.5, count: count)
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            return (luma, rgba)
        }
        let cs = CGColorSpaceCreateDeviceRGB()
        if let ctx = CGContext(
            data: &rgba, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
            space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) {
            ctx.interpolationQuality = .medium
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: width, height: height))
            for i in 0..<count {
                let off = i * 4
                let r = Float(rgba[off]) / 255.0
                let g = Float(rgba[off + 1]) / 255.0
                let b = Float(rgba[off + 2]) / 255.0
                luma[i] = 0.299 * r + 0.587 * g + 0.114 * b
            }
        }
        return (luma, rgba)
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

    private func make4x4(_ a: [Float]) -> simd_float4x4 {
        simd_float4x4(
            SIMD4<Float>(a[0], a[1], a[2], a[3]),
            SIMD4<Float>(a[4], a[5], a[6], a[7]),
            SIMD4<Float>(a[8], a[9], a[10], a[11]),
            SIMD4<Float>(a[12], a[13], a[14], a[15])
        )
    }

    private func make3x3(_ a: [Float]) -> simd_float3x3 {
        simd_float3x3(
            SIMD3<Float>(a[0], a[1], a[2]),
            SIMD3<Float>(a[3], a[4], a[5]),
            SIMD3<Float>(a[6], a[7], a[8])
        )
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

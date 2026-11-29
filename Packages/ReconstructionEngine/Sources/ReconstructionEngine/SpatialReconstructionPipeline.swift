import Foundation
import CoreGraphics
import ImageIO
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

/// Universal v0.0.4 Spatial Reconstruction Pipeline:
/// Runs ONE unified Pure-Metal Multi-View Stereo + High-Res 3D Volumetric TSDF + Surface Nets
/// mesh pipeline across ALL iPhones (Apple5/A12 XS Max through Apple9/A18) with zero sparse fallback,
/// and additionally trains on-device 3DGS (.spz) on Apple7+ (iPhone 12+) devices when quality != .preview.
public actor SpatialReconstructionPipeline: TerrainReconstructor {

    public nonisolated var engineName: String {
        "见山 v0.0.4 通用纯金属多视角 MVS + 3D 立体网格 / 3DGS 重建引擎"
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

        // Resolve true project bundle directory regardless of whether outputModelURL sits in reconstruction/ or outputs/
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
            message: "正在加载关键帧并准备纯金属多视角立体重建..."
        ))

        let allFrames = try loadAllKeyframes(from: inputFramesDirectory)
        guard allFrames.count >= 5 else {
            throw ReconstructionError.insufficientFrames(minimumRequired: 5)
        }

        // Stage 1: Physical Motion-Blur Filtering (always preserves >= 5 frames)
        try checkNotCancelledOrSuspended()
        let filterResult = JianshanFrameQualityFilter.filter(frames: allFrames, parameters: FrameQualityParameters())
        let keptIndices = filterResult.keptIndices.count >= 5 ? filterResult.keptIndices : Array(allFrames.indices)
        let selectedFrames = keptIndices.map { allFrames[$0] }

        // Stage 2: Universal Pure-Metal MVS (Census + Multi-View Plane-Sweep + Bilateral Aggregation + Consistency)
        // Runs natively on ALL iPhones (A12 XS Max through A18) with zero MLX dependency!
        let mvsLongSide = quality == .high ? 320 : (quality == .standard ? 256 : 192)
        let numDepths = quality == .high ? 64 : 48
        continuation.yield(ReconstructionProgress(
            fractionCompleted: 0.08,
            stage: .matchingFeatures,
            message: "正在解码 \(selectedFrames.count) 帧并计算多视角 Census 特征..."
        ))

        var mvsFrames: [PureMetalMVSEngine.Keyframe] = []
        mvsFrames.reserveCapacity(selectedFrames.count)
        for (idx, meta) in selectedFrames.enumerated() {
            try checkNotCancelledOrSuspended()
            let imgURL = resolveImageURL(for: meta, in: inputFramesDirectory)
            guard let decoded = decodeFrameForMVS(at: imgURL, targetLongSide: mvsLongSide) else { continue }
            let c2w = matrixFromFlat16(meta.cameraTransform)
            let (fx, fy, cx, cy) = parseScaledIntrinsics(
                raw: meta.intrinsics,
                origW: decoded.origWidth, origH: decoded.origHeight,
                scaledW: decoded.width, scaledH: decoded.height
            )
            let census = pureMetalMVS.computeCensus(luma: decoded.luma, width: decoded.width, height: decoded.height)
            guard census.count == decoded.width * decoded.height else { continue }
            mvsFrames.append(PureMetalMVSEngine.Keyframe(
                index: idx,
                width: decoded.width,
                height: decoded.height,
                fx: fx, fy: fy, cx: cx, cy: cy,
                cameraToWorld: c2w,
                luma: decoded.luma,
                rgba: decoded.rgba,
                census: census
            ))
            if idx % 4 == 0 {
                continuation.yield(ReconstructionProgress(
                    fractionCompleted: 0.08 + 0.14 * Double(idx + 1) / Double(selectedFrames.count),
                    stage: .matchingFeatures,
                    message: "特征提取 \(idx + 1)/\(selectedFrames.count)..."
                ))
            }
        }
        guard mvsFrames.count >= 3 else {
            throw ReconstructionError.insufficientFrames(minimumRequired: 5)
        }

        // Compute raw Plane-Sweep MVS depth for every keyframe
        for i in mvsFrames.indices {
            try checkNotCancelledOrSuspended()
            let refs = PureMetalMVSEngine.selectReferences(
                target: mvsFrames[i],
                candidates: mvsFrames,
                maxRefs: 4,
                minBaseline: 0.02,
                maxBaseline: 1.8,
                maxAngleDeg: 55.0
            )
            if !refs.isEmpty,
               let raw = pureMetalMVS.estimateDepth(target: mvsFrames[i], references: refs, depthMin: 0.22, depthMax: 5.0, numDepths: numDepths) {
                mvsFrames[i].rawDepth = raw.depths
                mvsFrames[i].rawConf = raw.confidence
            }
            continuation.yield(ReconstructionProgress(
                fractionCompleted: 0.22 + 0.30 * Double(i + 1) / Double(mvsFrames.count),
                stage: .denseReconstruction,
                message: "多视角稠密立体匹配 \(i + 1)/\(mvsFrames.count)..."
            ))
        }

        // Stage 3: Multi-View Geometric Consistency Filter + High-Res 3D Volumetric TSDF Fusion (GPU Metal)
        let voxelSize: Float = quality == .high ? 0.012 : (quality == .standard ? 0.016 : 0.024)
        let tsdf = TSDFFusionEngine(voxelSize: voxelSize, maxChunks: 6144)
        var integratedFrames = 0

        for i in mvsFrames.indices {
            try checkNotCancelledOrSuspended()
            guard let rawD = mvsFrames[i].rawDepth, let rawC = mvsFrames[i].rawConf else { continue }
            let neighbors: [(kf: PureMetalMVSEngine.Keyframe, depth: [Float])] = mvsFrames.enumerated().compactMap { j, other in
                guard j != i, let d = other.rawDepth else { return nil }
                let dist = simd_distance(mvsFrames[i].cameraCenter, other.cameraCenter)
                guard dist >= 0.018, dist <= 1.8 else { return nil }
                return (other, d)
            }
            // Adaptive consistency: prefer 2-view strict agreement, relax to 1-view if indoor texture is sparse
            var chosen = pureMetalMVS.filterConsistency(
                target: mvsFrames[i],
                targetDepth: rawD,
                targetConf: rawC,
                neighbors: Array(neighbors.prefix(6)),
                minConsistent: neighbors.count >= 2 ? 2 : 1,
                maxRelError: 0.05
            )
            if chosen.validPixelCount < 150 && !neighbors.isEmpty {
                chosen = pureMetalMVS.filterConsistency(
                    target: mvsFrames[i],
                    targetDepth: rawD,
                    targetConf: rawC,
                    neighbors: Array(neighbors.prefix(6)),
                    minConsistent: 1,
                    maxRelError: 0.075
                )
            }
            guard chosen.validPixelCount >= 60 else { continue }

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

            continuation.yield(ReconstructionProgress(
                fractionCompleted: 0.52 + 0.30 * Double(i + 1) / Double(mvsFrames.count),
                stage: .denseReconstruction,
                message: "三维体素融合 \(i + 1)/\(mvsFrames.count)..."
            ))
        }

        // If strict multi-view consistency yielded too few frames (e.g. subtle indoor motion),
        // fuse high-confidence MVS depths directly so valid captures still reconstruct cleanly.
        if integratedFrames < 2 {
            for i in mvsFrames.indices {
                guard let rawD = mvsFrames[i].rawDepth, let rawC = mvsFrames[i].rawConf else { continue }
                var filteredD = [Float](repeating: 0, count: rawD.count)
                var valid = 0
                for p in rawD.indices where rawD[p] > 0.15 && rawC[p] >= 0.20 {
                    filteredD[p] = rawD[p]
                    valid += 1
                }
                guard valid >= 60 else { continue }
                let fusionInput = FusionDepthInput(
                    width: mvsFrames[i].width,
                    height: mvsFrames[i].height,
                    depths: filteredD,
                    confidence: rawC,
                    rgbBytes: mvsFrames[i].rgba,
                    camToWorld: mvsFrames[i].cameraToWorld,
                    fx: mvsFrames[i].fx,
                    fy: mvsFrames[i].fy,
                    cx: mvsFrames[i].cx,
                    cy: mvsFrames[i].cy,
                    isLiDAR: false
                )
                _ = await tsdf.integrate(fusionInput, sampleStride: 1, frameBaseWeight: 0.8, preferGPU: true)
                integratedFrames += 1
            }
        }

        guard integratedFrames >= 2 else {
            throw ReconstructionError.sessionFailed("多视角匹配深度有效帧不足，请缓慢移动并多角度扫描目标物体。")
        }

        try checkNotCancelledOrSuspended()
        continuation.yield(ReconstructionProgress(
            fractionCompleted: 0.86,
            stage: .smoothingIterations,
            message: "正在抽取连续水密 3D 三角网格并清理浮游噪点..."
        ))

        let rawMesh = await tsdf.extractFullTerrainMesh(minConfidenceWeight: 0.8)
        let cleaned = MeshPostProcessor.cleanAndSmooth(rawMesh, smoothingIterations: 2, minComponentTriangles: 24)
        let finalMesh = cleaned.triangles.isEmpty ? rawMesh : cleaned
        guard !finalMesh.triangles.isEmpty else {
            throw ReconstructionError.sessionFailed("体素融合后未提取到有效三维表面，请增加拍摄角度与纹理覆盖后重试。")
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

        // Optional additive 3DGS pass on Apple7+ (iPhone 12+) when quality == .high
        let supportsApple7GPU = MTLCreateSystemDefaultDevice()?.supportsFamily(.apple7) ?? false
        if supportsApple7GPU && quality == .high {
            do {
                let stage3PLY = reconDir.appendingPathComponent("stage3_seed_cloud.ply")
                try meshIO.writePLY(finalMesh, to: stage3PLY)
                let memoryTier = DeviceMemoryTier.detectCurrent()
                let trainingConfig = GaussianTrainingConfiguration(quality: quality, memoryTier: memoryTier)
                let poses = selectedFrames.map { matrixFromFlat16($0.cameraTransform) }
                let gsOut = try await gaussianPipeline.trainAndExtractMesh(
                    captureDir: inputFramesDirectory,
                    frames: selectedFrames,
                    refinedPoses: poses,
                    seedCloudPLY: stage3PLY,
                    outputDirectory: outputsDir,
                    config: trainingConfig,
                    memoryTier: memoryTier
                ) { frac, msg in
                    continuation.yield(ReconstructionProgress(
                        fractionCompleted: 0.88 + 0.11 * frac,
                        stage: .texturing,
                        message: "3DGS 视觉增强：\(msg)"
                    ))
                }
                continuation.yield(ReconstructionProgress(
                    fractionCompleted: 1.0,
                    stage: .completed,
                    message: "立体网格（\(finalMesh.triangles.count) 面）与 3DGS（\(gsOut.gaussianCount) 高斯）重建完成",
                    outputModelURL: gsOut.spzURL
                ))
                return
            } catch {
                // Keep the already-verified Pure-Metal MVS + TSDF 3D mesh intact
            }
        }

        continuation.yield(ReconstructionProgress(
            fractionCompleted: 1.0,
            stage: .completed,
            message: "纯金属多视角 3D 立体网格重建完成（\(finalMesh.triangles.count) 三角面）",
            outputModelURL: outputModelURL
        ))
    }

    // MARK: - Helpers

    private func checkNotCancelledOrSuspended() throws {
        if isCancelled || Task.isCancelled {
            throw CancellationError()
        }
        if backgroundSuspended {
            throw ReconstructionError.sessionFailed("应用已切至后台，请返回前台重新点击开始重建。")
        }
    }

    private func loadAllKeyframes(from captureDir: URL) throws -> [KeyframeMeta] {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601

        // 1. Canonical TerrainProjectBundleStore format: raw_capture/poses.jsonl (one KeyframeMeta JSON per line)
        let parentDir = captureDir.deletingLastPathComponent()
        let jsonlCandidates = [
            parentDir.appendingPathComponent("poses.jsonl"),
            captureDir.appendingPathComponent("poses.jsonl"),
            captureDir.appendingPathComponent("raw_capture/poses.jsonl")
        ]
        for url in jsonlCandidates where FileManager.default.fileExists(atPath: url.path) {
            if let content = try? String(contentsOf: url, encoding: .utf8) {
                let parsed = content
                    .components(separatedBy: .newlines)
                    .filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
                    .compactMap { line -> KeyframeMeta? in
                        guard let data = line.data(using: .utf8) else { return nil }
                        return try? decoder.decode(KeyframeMeta.self, from: data)
                    }
                if !parsed.isEmpty { return parsed }
            }
        }

        // 2. Fallback JSON array format (used by offline fixtures & unit tests)
        let jsonCandidates = [
            captureDir.appendingPathComponent("keyframes.json"),
            parentDir.appendingPathComponent("keyframes.json"),
            captureDir.appendingPathComponent("raw_capture/keyframes.json")
        ]
        for url in jsonCandidates where FileManager.default.fileExists(atPath: url.path) {
            let data = try Data(contentsOf: url)
            if let arr = try? decoder.decode([KeyframeMeta].self, from: data), !arr.isEmpty {
                return arr
            }
            if let arr = try? JSONDecoder().decode([KeyframeMeta].self, from: data), !arr.isEmpty {
                return arr
            }
        }
        throw ReconstructionError.insufficientFrames(minimumRequired: 5)
    }

    private func resolveImageURL(for meta: KeyframeMeta, in captureDir: URL) -> URL {
        let direct = captureDir.appendingPathComponent(meta.imageFilename)
        if FileManager.default.fileExists(atPath: direct.path) { return direct }
        let nested = captureDir.appendingPathComponent("frames").appendingPathComponent(meta.imageFilename)
        if FileManager.default.fileExists(atPath: nested.path) { return nested }
        return captureDir.deletingLastPathComponent().appendingPathComponent("frames").appendingPathComponent(meta.imageFilename)
    }

    private func decodeFrameForMVS(
        at url: URL,
        targetLongSide: Int
    ) -> (rgba: [UInt8], luma: [UInt8], width: Int, height: Int, origWidth: Int, origHeight: Int)? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
              let origW = props[kCGImagePropertyPixelWidth] as? Int,
              let origH = props[kCGImagePropertyPixelHeight] as? Int,
              origW > 0, origH > 0 else { return nil }

        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceThumbnailMaxPixelSize: targetLongSide,
            kCGImageSourceCreateThumbnailWithTransform: false
        ]
        guard let cgImg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
        let w = cgImg.width
        let h = cgImg.height
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let ok = CGContext(
            data: &rgba, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        )?.draw(cgImg, in: CGRect(x: 0, y: 0, width: w, height: h)) != nil
        guard ok else { return nil }

        var luma = [UInt8](repeating: 0, count: w * h)
        for i in 0..<(w * h) {
            let r = Int(rgba[i * 4 + 0])
            let g = Int(rgba[i * 4 + 1])
            let b = Int(rgba[i * 4 + 2])
            luma[i] = UInt8(clamping: (77 * r + 150 * g + 29 * b) >> 8)
        }
        return (rgba, luma, w, h, origW, origH)
    }

    private func parseScaledIntrinsics(
        raw: [Float],
        origW: Int, origH: Int,
        scaledW: Int, scaledH: Int
    ) -> (fx: Float, fy: Float, cx: Float, cy: Float) {
        let sx = Float(scaledW) / Float(max(origW, 1))
        let sy = Float(scaledH) / Float(max(origH, 1))
        if raw.count >= 9 && raw[0] > 10 && raw[4] > 10 {
            return (raw[0] * sx, raw[4] * sy, raw[6] * sx, raw[7] * sy)
        }
        let f = Float(max(scaledW, scaledH)) * 0.85
        return (f, f, Float(scaledW) * 0.5, Float(scaledH) * 0.5)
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

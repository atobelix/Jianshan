import Foundation
import CoreML
import Vision
import CoreImage
import simd
import JianshanDomain

/// On-device Apple Neural Engine (ANE) monocular depth estimator powered by Apple's official
/// `DepthAnythingV2SmallF16` Core ML model, supporting both `VNPixelBufferObservation` and
/// `VNCoreMLFeatureValueObservation` (`MLMultiArray` / `CVPixelBuffer`) outputs with
/// `autoreleasepool` memory hygiene and robust 2-pass metric scale-shift alignment.
public final class CoreMLDepthEstimator: @unchecked Sendable {
    public static let modelBaseName = "DepthAnythingV2SmallF16"
    /// Immutable after init; `VNCoreMLModel` and `CIContext` are safe for concurrent inference requests.
    private let vnModel: VNCoreMLModel?
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    public init() {
        let loaded = Self.loadAvailableModel()
        self.vnModel = loaded
        if loaded != nil {
            JianshanLog.reconstruction.info("Depth model: bundled (\(Self.modelBaseName, privacy: .public))")
        } else {
            JianshanLog.reconstruction.notice("Depth model: absent (falling back to cross-validated sparse cloud)")
        }
    }

    public var isModelAvailable: Bool {
        vnModel != nil
    }

    public static func compiledModelURL() -> URL? {
        if let bundled = Bundle.main.url(forResource: modelBaseName, withExtension: "mlmodelc") {
            return bundled
        }
        if let subBundled = Bundle.main.url(forResource: modelBaseName, withExtension: "mlmodelc", subdirectory: "Models") {
            return subBundled
        }
        if let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            let local = appSupport
                .appendingPathComponent("JianshanModels", isDirectory: true)
                .appendingPathComponent("\(modelBaseName).mlmodelc")
            if FileManager.default.fileExists(atPath: local.path) {
                return local
            }
        }
        return nil
    }

    private static func loadAvailableModel() -> VNCoreMLModel? {
        guard let url = compiledModelURL() else { return nil }
        let config = MLModelConfiguration()
        config.computeUnits = .all // Apple Neural Engine (ANE) first
        guard let mlModel = try? MLModel(contentsOf: url, configuration: config) else { return nil }
        return try? VNCoreMLModel(for: mlModel)
    }

    /// Runs Depth Anything V2 on ANE and aligns relative inverse depth in exact disparity space
    /// (`1/z = alpha * d_rel + beta`) against ARKit + evolving TSDF surface anchors.
    public func predictMetricDepthFrame(
        imageURL: URL,
        keyframe: KeyframeMeta,
        anchorPoints: [[Double]]
    ) -> DepthMapFrame? {
        autoreleasepool {
            guard let vnModel,
                  let ciImage = CIImage(contentsOf: imageURL),
                  keyframe.cameraTransform.count == 16,
                  keyframe.intrinsics.count == 9 else {
                return nil
            }

            let request = VNCoreMLRequest(model: vnModel)
            request.imageCropAndScaleOption = .scaleFill
            let handler = VNImageRequestHandler(ciImage: ciImage, options: [:])
            do {
                try handler.perform([request])
            } catch {
                JianshanLog.reconstruction.error("Core ML depth inference failed: \(error.localizedDescription, privacy: .public)")
                return nil
            }

            let depthMap: (width: Int, height: Int, values: [Float])
            if let pbObs = request.results?.first as? VNPixelBufferObservation {
                depthMap = extractFloatDepthMap(from: pbObs.pixelBuffer)
            } else if let fvObs = request.results?.first as? VNCoreMLFeatureValueObservation {
                if let pb = fvObs.featureValue.imageBufferValue {
                    depthMap = extractFloatDepthMap(from: pb)
                } else if let arr = fvObs.featureValue.multiArrayValue {
                    depthMap = extractFloatDepthMap(from: arr)
                } else {
                    return nil
                }
            } else {
                return nil
            }

            guard depthMap.width > 4, depthMap.height > 4, !depthMap.values.isEmpty else {
                return nil
            }

            let camToWorld = matrix4x4(from: keyframe.cameraTransform)
            let worldToCam = camToWorld.inverse
            let intrinsics = matrix3x3(from: keyframe.intrinsics)
            let imgW = Float(ciImage.extent.width)
            let imgH = Float(ciImage.extent.height)
            guard imgW > 1, imgH > 1 else { return nil }

            // Align in exact disparity space: 1/z_metric = alpha * d_rel + beta
            var dispPairs: [(rel: Double, metric: Double)] = []
            for p in anchorPoints where p.count == 3 {
                let camH = worldToCam * SIMD4<Float>(Float(p[0]), Float(p[1]), Float(p[2]), 1.0)
                let zMetric = Double(-camH.z)
                guard zMetric > 0.25 && zMetric < 8.5 else { continue }
                let proj = intrinsics * SIMD3<Float>(camH.x / (-camH.z), -camH.y / (-camH.z), 1.0)
                let uNorm = Double(proj.x / imgW)
                let vNorm = Double(proj.y / imgH)
                guard uNorm >= 0.03 && uNorm <= 0.97 && vNorm >= 0.03 && vNorm <= 0.97 else { continue }

                let dx = min(max(Int(uNorm * Double(depthMap.width)), 0), depthMap.width - 1)
                let dy = min(max(Int(vNorm * Double(depthMap.height)), 0), depthMap.height - 1)
                let dRel = Double(depthMap.values[dy * depthMap.width + dx])
                if dRel.isFinite && dRel > 1e-4 {
                    dispPairs.append((rel: dRel, metric: 1.0 / zMetric))
                }
            }

            guard let (alpha, beta) = Self.solveRobustScaleShift(pairs: dispPairs), alpha > 1e-6 else {
                return nil
            }

            // Quality gate: verify median metric depth error on anchor pairs is reasonable (< 0.14m)
            // so wildly drifted frames do not spawn double-walled ghost layers in the TSDF.
            let metricErrors: [Double] = dispPairs.compactMap { pair in
                let predInvZ = alpha * pair.rel + beta
                guard predInvZ > 0.12 else { return nil }
                return abs((1.0 / predInvZ) - (1.0 / pair.metric))
            }.sorted()
            if !metricErrors.isEmpty, metricErrors[metricErrors.count / 2] > 0.14 {
                JianshanLog.reconstruction.notice("Skipping drifted depth frame (median error \(metricErrors[metricErrors.count / 2])m)")
                return nil
            }

            let fx = intrinsics.columns.0.x * (Float(depthMap.width) / imgW)
            let fy = intrinsics.columns.1.y * (Float(depthMap.height) / imgH)
            let cx = intrinsics.columns.2.x * (Float(depthMap.width) / imgW)
            let cy = intrinsics.columns.2.y * (Float(depthMap.height) / imgH)
            guard fx > 1, fy > 1 else { return nil }

            var metricDepths = [Float](repeating: 0, count: depthMap.width * depthMap.height)
            for i in 0..<metricDepths.count {
                let dRel = Double(depthMap.values[i])
                guard dRel.isFinite && dRel > 1e-4 else { continue }
                let invZ = alpha * dRel + beta
                guard invZ > 0.12 && invZ < 4.0 else { continue } // 0.25m .. 8.3m
                metricDepths[i] = Float(1.0 / invZ)
            }

            let rgbBytes = renderRGBBytes(ciImage: ciImage, width: depthMap.width, height: depthMap.height)
            return DepthMapFrame(
                width: depthMap.width,
                height: depthMap.height,
                depths: metricDepths,
                rgbBytes: rgbBytes,
                camToWorld: camToWorld,
                fx: fx,
                fy: fy,
                cx: cx,
                cy: cy
            )
        }
    }

    public func backprojectMetricCloud(
        imageURL: URL,
        keyframe: KeyframeMeta,
        anchorPoints: [[Double]],
        sampleStride: Int = 14
    ) -> (points: [[Double]], colors: [[UInt8]])? {
        autoreleasepool {
            guard let vnModel,
                  let ciImage = CIImage(contentsOf: imageURL),
                  keyframe.cameraTransform.count == 16,
                  keyframe.intrinsics.count == 9 else {
                return nil
            }

            let request = VNCoreMLRequest(model: vnModel)
            request.imageCropAndScaleOption = .scaleFill
            let handler = VNImageRequestHandler(ciImage: ciImage, options: [:])
            do {
                try handler.perform([request])
            } catch {
                return nil
            }

            let depthMap: (width: Int, height: Int, values: [Float])
            if let pbObs = request.results?.first as? VNPixelBufferObservation {
                depthMap = extractFloatDepthMap(from: pbObs.pixelBuffer)
            } else if let fvObs = request.results?.first as? VNCoreMLFeatureValueObservation {
                if let pb = fvObs.featureValue.imageBufferValue {
                    depthMap = extractFloatDepthMap(from: pb)
                } else if let arr = fvObs.featureValue.multiArrayValue {
                    depthMap = extractFloatDepthMap(from: arr)
                } else {
                    return nil
                }
            } else {
                return nil
            }

            guard depthMap.width > 0, depthMap.height > 0, !depthMap.values.isEmpty else {
                return nil
            }

            let camToWorld = matrix4x4(from: keyframe.cameraTransform)
            let worldToCam = camToWorld.inverse
            let intrinsics = matrix3x3(from: keyframe.intrinsics)
            let imgW = Float(ciImage.extent.width)
            let imgH = Float(ciImage.extent.height)
            guard imgW > 1, imgH > 1 else { return nil }

            // 1. Align relative inverse depth to ARKit verified 3D anchors
            var pairs: [(rel: Double, metric: Double)] = []
            for p in anchorPoints where p.count == 3 {
                let camH = worldToCam * SIMD4<Float>(Float(p[0]), Float(p[1]), Float(p[2]), 1.0)
                let zMetric = Double(-camH.z)
                guard zMetric > 0.25 && zMetric < 10.0 else { continue }
                let proj = intrinsics * SIMD3<Float>(camH.x / (-camH.z), -camH.y / (-camH.z), 1.0)
                let uNorm = Double(proj.x / imgW)
                let vNorm = Double(proj.y / imgH)
                guard uNorm >= 0.02 && uNorm <= 0.98 && vNorm >= 0.02 && vNorm <= 0.98 else { continue }

                let dx = min(max(Int(uNorm * Double(depthMap.width)), 0), depthMap.width - 1)
                let dy = min(max(Int(vNorm * Double(depthMap.height)), 0), depthMap.height - 1)
                let dRel = Double(depthMap.values[dy * depthMap.width + dx])
                if dRel.isFinite && dRel > 1e-4 {
                    pairs.append((rel: 1.0 / dRel, metric: zMetric))
                }
            }

            guard let (scaleA, shiftB) = Self.solveRobustScaleShift(pairs: pairs) else {
                return nil
            }

            // 2. Render keyframe RGB bitmap at depth map resolution for O(1) color lookup
            let rgbBytes = renderRGBBytes(ciImage: ciImage, width: depthMap.width, height: depthMap.height)
            let fx = intrinsics.columns.0.x * (Float(depthMap.width) / imgW)
            let fy = intrinsics.columns.1.y * (Float(depthMap.height) / imgH)
            let cx = intrinsics.columns.2.x * (Float(depthMap.width) / imgW)
            let cy = intrinsics.columns.2.y * (Float(depthMap.height) / imgH)
            guard fx > 1, fy > 1 else { return nil }

            var outPoints: [[Double]] = []
            var outColors: [[UInt8]] = []
            let step = max(4, sampleStride)

            for y in stride(from: step, to: depthMap.height - step, by: step) {
                for x in stride(from: step, to: depthMap.width - step, by: step) {
                    let dRel = Double(depthMap.values[y * depthMap.width + x])
                    guard dRel.isFinite && dRel > 1e-4 else { continue }
                    let z = scaleA * (1.0 / dRel) + shiftB
                    guard z > 0.25 && z < 8.0 else { continue }

                    let xCam = (Float(x) - cx) * Float(z) / fx
                    let yCam = -(Float(y) - cy) * Float(z) / fy
                    let worldH = camToWorld * SIMD4<Float>(xCam, yCam, -Float(z), 1.0)
                    outPoints.append([Double(worldH.x), Double(worldH.y), Double(worldH.z)])

                    let idx = (y * depthMap.width + x) * 4
                    if idx + 2 < rgbBytes.count {
                        outColors.append([rgbBytes[idx], rgbBytes[idx + 1], rgbBytes[idx + 2]])
                    } else {
                        outColors.append([148, 152, 146])
                    }
                }
            }
            return (outPoints, outColors)
        }
    }

    public static func solveRobustScaleShift(pairs: [(rel: Double, metric: Double)]) -> (Double, Double)? {
        guard pairs.count >= 6 else { return nil }

        func fit(_ pts: [(rel: Double, metric: Double)]) -> (Double, Double)? {
            guard pts.count >= 3 else { return nil }
            let n = Double(pts.count)
            let mx = pts.reduce(0.0) { $0 + $1.rel } / n
            let my = pts.reduce(0.0) { $0 + $1.metric } / n
            var num = 0.0, den = 0.0
            for p in pts {
                let dx = p.rel - mx
                num += dx * (p.metric - my)
                den += dx * dx
            }
            guard den > 1e-10 else { return nil }
            let a = num / den
            let b = my - a * mx
            guard a.isFinite && b.isFinite && a > 0 else { return nil }
            return (a, b)
        }

        guard let (a1, b1) = fit(pairs) else { return nil }
        let residuals = pairs.map { abs($0.metric - (a1 * $0.rel + b1)) }
        let sorted = residuals.sorted()
        let mad = max(sorted[sorted.count / 2] * 1.4826, 0.05)
        let inliers = zip(pairs, residuals).filter { $0.1 <= 2.5 * mad }.map(\.0)
        return fit(inliers) ?? (a1, b1)
    }

    private func extractFloatDepthMap(from buffer: CVPixelBuffer) -> (width: Int, height: Int, values: [Float]) {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }

        let w = CVPixelBufferGetWidth(buffer)
        let h = CVPixelBufferGetHeight(buffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        let format = CVPixelBufferGetPixelFormatType(buffer)
        guard let base = CVPixelBufferGetBaseAddress(buffer), w > 0, h > 0 else {
            return (0, 0, [])
        }

        var out = [Float](repeating: 0, count: w * h)
        if format == kCVPixelFormatType_OneComponent32Float || format == kCVPixelFormatType_DepthFloat32 {
            for y in 0..<h {
                let rowPtr = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float.self)
                for x in 0..<w { out[y * w + x] = rowPtr[x] }
            }
        } else if format == kCVPixelFormatType_OneComponent16Half || format == kCVPixelFormatType_DepthFloat16 {
            for y in 0..<h {
                let rowPtr = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float16.self)
                for x in 0..<w { out[y * w + x] = Float(rowPtr[x]) }
            }
        }
        return (w, h, out)
    }

    private func extractFloatDepthMap(from array: MLMultiArray) -> (width: Int, height: Int, values: [Float]) {
        let shape = array.shape.map(\.intValue)
        guard shape.count >= 2 else { return (0, 0, []) }
        let h = shape[shape.count - 2]
        let w = shape[shape.count - 1]
        let total = w * h
        guard total > 0, array.count >= total else { return (0, 0, []) }

        var out = [Float](repeating: 0, count: total)
        switch array.dataType {
        case .float32:
            let ptr = array.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<total { out[i] = ptr[i] }
        case .float16:
            let ptr = array.dataPointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<total { out[i] = Float(ptr[i]) }
        case .double:
            let ptr = array.dataPointer.assumingMemoryBound(to: Double.self)
            for i in 0..<total { out[i] = Float(ptr[i]) }
        default:
            for i in 0..<total { out[i] = array[i].floatValue }
        }
        return (w, h, out)
    }

    private func renderRGBBytes(ciImage: CIImage, width: Int, height: Int) -> [UInt8] {
        let sx = CGFloat(width) / max(ciImage.extent.width, 1)
        let sy = CGFloat(height) / max(ciImage.extent.height, 1)
        let scaled = ciImage.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        ciContext.render(
            scaled,
            toBitmap: &bytes,
            rowBytes: width * 4,
            bounds: CGRect(x: 0, y: 0, width: width, height: height),
            format: .RGBA8,
            colorSpace: CGColorSpaceCreateDeviceRGB()
        )
        return bytes
    }

    private func matrix4x4(from a: [Float]) -> simd_float4x4 {
        simd_float4x4(
            SIMD4<Float>(a[0], a[1], a[2], a[3]),
            SIMD4<Float>(a[4], a[5], a[6], a[7]),
            SIMD4<Float>(a[8], a[9], a[10], a[11]),
            SIMD4<Float>(a[12], a[13], a[14], a[15])
        )
    }

    private func matrix3x3(from a: [Float]) -> simd_float3x3 {
        simd_float3x3(
            SIMD3<Float>(a[0], a[1], a[2]),
            SIMD3<Float>(a[3], a[4], a[5]),
            SIMD3<Float>(a[6], a[7], a[8])
        )
    }
}

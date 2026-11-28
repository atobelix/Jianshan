import Foundation
import CoreML
import Vision
import CoreImage
import simd
import JianshanDomain

/// Raw relative inverse-depth (disparity) map in sensor landscape-right pixel coordinates,
/// ready for Float16 disk caching and downstream metric scale locking.
public struct DisparityMap: Sendable {
    public let width: Int
    public let height: Int
    /// Relative inverse depth in sensor coordinates (row-major `y * width + x`, > 0 valid).
    public let values: [Float]
    public let sensorWidth: Int
    public let sensorHeight: Int

    public init(width: Int, height: Int, values: [Float], sensorWidth: Int, sensorHeight: Int) {
        self.width = width
        self.height = height
        self.values = values
        self.sensorWidth = sensorWidth
        self.sensorHeight = sensorHeight
    }

    /// Persists as compact binary Float16 file: [magic: UInt32, width: UInt32, height: UInt32, sensorW: UInt32, sensorH: UInt32, Float16...]
    public func writeFloat16Cache(to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var data = Data(capacity: 20 + values.count * 2)
        var header: [UInt32] = [0x4A534432, UInt32(width), UInt32(height), UInt32(sensorWidth), UInt32(sensorHeight)]
        header.withUnsafeBytes { data.append(contentsOf: $0) }
        var halfs = [Float16](repeating: 0, count: values.count)
        for i in 0..<values.count {
            let v = values[i]
            halfs[i] = v.isFinite ? Float16(v) : 0
        }
        halfs.withUnsafeBytes { data.append(contentsOf: $0) }
        try data.write(to: url, options: .atomic)
    }

    public static func readFloat16Cache(from url: URL) -> DisparityMap? {
        guard let data = try? Data(contentsOf: url), data.count >= 20 else { return nil }
        let header: [UInt32] = data.prefix(20).withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
        guard header.count == 5, header[0] == 0x4A534432 else { return nil }
        let w = Int(header[1]), h = Int(header[2])
        let sw = Int(header[3]), sh = Int(header[4])
        let count = w * h
        guard w > 4, h > 4, data.count == 20 + count * 2 else { return nil }
        var values = [Float](repeating: 0, count: count)
        data.dropFirst(20).withUnsafeBytes { raw in
            let ptr = raw.bindMemory(to: Float16.self)
            for i in 0..<count { values[i] = Float(ptr[i]) }
        }
        return DisparityMap(width: w, height: h, values: values, sensorWidth: sw, sensorHeight: sh)
    }
}

/// Gravity/orientation-aware Core ML monocular depth estimator (`DepthAnythingV2SmallF16`).
/// - Rotates landscape-right ARKit sensor frames upright before ANE inference so gravity/ground priors hold.
/// - Inverse-rotates the output disparity back into exact sensor pixel space so ARKit intrinsics remain aligned.
/// - Reads native model input dimensions from `MLModel.modelDescription` and scales `fx`/`fy` independently.
public final class OrientedDepthEstimator: @unchecked Sendable {
    public static let modelBaseName = "DepthAnythingV2SmallF16"

    private let vnModel: VNCoreMLModel?
    public let nativeInputSize: (width: Int, height: Int)

    public init() {
        let loaded = Self.loadAvailableModel()
        self.vnModel = loaded?.vnModel
        self.nativeInputSize = loaded?.inputSize ?? (518, 392)
        if loaded != nil {
            JianshanLog.reconstruction.info("DepthKit model loaded: \(Self.modelBaseName, privacy: .public) (\(self.nativeInputSize.width)x\(self.nativeInputSize.height))")
        } else {
            JianshanLog.reconstruction.notice("DepthKit model absent (simulator or unbundled build)")
        }
    }

    public var isModelAvailable: Bool { vnModel != nil }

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

    private static func loadAvailableModel() -> (vnModel: VNCoreMLModel, inputSize: (Int, Int))? {
        guard let url = compiledModelURL() else { return nil }
        let config = MLModelConfiguration()
        config.computeUnits = .all
        guard let mlModel = try? MLModel(contentsOf: url, configuration: config),
              let vnModel = try? VNCoreMLModel(for: mlModel) else {
            return nil
        }
        var dims = (518, 392)
        for (_, desc) in mlModel.modelDescription.inputDescriptionsByName {
            if let constraint = desc.imageConstraint, constraint.pixelsWide > 0, constraint.pixelsHigh > 0 {
                dims = (constraint.pixelsWide, constraint.pixelsHigh)
                break
            }
        }
        return (vnModel, dims)
    }

    /// Infers an upright-oriented disparity map and maps it back to sensor landscape-right coordinates.
    /// `orientationCode`: 0=portrait (rotate 90° CW for upright), 1=landscapeLeft (180°), 2=landscapeRight (0°), 3=upsideDown (270° CW).
    public func estimateDisparity(
        ciImage: CIImage,
        orientationCode: Int
    ) -> DisparityMap? {
        autoreleasepool {
            guard let vnModel else { return nil }
            let sensorW = Int(ciImage.extent.width)
            let sensorH = Int(ciImage.extent.height)
            guard sensorW > 16, sensorH > 16 else { return nil }

            let cgOrient = Self.cgOrientationForUpright(orientationCode: orientationCode)
            let uprightImage = (cgOrient == .up) ? ciImage : ciImage.oriented(cgOrient)

            let request = VNCoreMLRequest(model: vnModel)
            request.imageCropAndScaleOption = .scaleFill
            let handler = VNImageRequestHandler(ciImage: uprightImage, options: [:])
            do {
                try handler.perform([request])
            } catch {
                JianshanLog.reconstruction.error("OrientedDepthEstimator inference error: \(error.localizedDescription, privacy: .public)")
                return nil
            }

            let raw: (width: Int, height: Int, values: [Float])
            if let pbObs = request.results?.first as? VNPixelBufferObservation {
                raw = extractFloatMap(from: pbObs.pixelBuffer)
            } else if let fvObs = request.results?.first as? VNCoreMLFeatureValueObservation {
                if let pb = fvObs.featureValue.imageBufferValue {
                    raw = extractFloatMap(from: pb)
                } else if let arr = fvObs.featureValue.multiArrayValue {
                    raw = extractFloatMap(from: arr)
                } else {
                    return nil
                }
            } else {
                return nil
            }

            guard raw.width > 4, raw.height > 4, !raw.values.isEmpty else { return nil }
            let rotatedBack = Self.inverseRotateToSensor(
                values: raw.values,
                width: raw.width,
                height: raw.height,
                orientationCode: orientationCode
            )
            return DisparityMap(
                width: rotatedBack.width,
                height: rotatedBack.height,
                values: rotatedBack.values,
                sensorWidth: sensorW,
                sensorHeight: sensorH
            )
        }
    }

    public func estimateDisparity(
        imageURL: URL,
        orientationCode: Int,
        cacheURL: URL? = nil
    ) -> DisparityMap? {
        if let cacheURL, let cached = DisparityMap.readFloat16Cache(from: cacheURL) {
            return cached
        }
        guard let ciImage = CIImage(contentsOf: imageURL) else { return nil }
        guard let map = estimateDisparity(ciImage: ciImage, orientationCode: orientationCode) else { return nil }
        if let cacheURL {
            try? map.writeFloat16Cache(to: cacheURL)
        }
        return map
    }

    /// Maps gravity vector (in device coordinates) to discrete capture orientation code (0=portrait, 1=landscapeLeft, 2=landscapeRight, 3=upsideDown).
    public static func orientationCode(fromGravity gravity: SIMD3<Float>) -> Int {
        if abs(gravity.y) >= abs(gravity.x) {
            return gravity.y <= 0 ? 0 : 3
        } else {
            return gravity.x <= 0 ? 2 : 1
        }
    }

    private static func cgOrientationForUpright(orientationCode: Int) -> CGImagePropertyOrientation {
        switch orientationCode {
        case 0: return .right      // Portrait: rotate landscape-right sensor 90° CW to upright
        case 1: return .down       // LandscapeLeft: rotate 180°
        case 3: return .left       // UpsideDown: rotate 90° CCW
        default: return .up        // LandscapeRight: sensor native
        }
    }

    /// Inverse-rotates disparity values from upright inference grid back to sensor landscape-right coordinates.
    public static func inverseRotateToSensor(
        values: [Float],
        width w: Int,
        height h: Int,
        orientationCode: Int
    ) -> (width: Int, height: Int, values: [Float]) {
        switch orientationCode {
        case 0:
            // Forward was 90° CW -> inverse is 90° CCW: sensorW = h, sensorH = w
            let outW = h, outH = w
            var out = [Float](repeating: 0, count: outW * outH)
            for y in 0..<h {
                for x in 0..<w {
                    let sx = y
                    let sy = (w - 1) - x
                    out[sy * outW + sx] = values[y * w + x]
                }
            }
            return (outW, outH, out)
        case 1:
            // Forward was 180° -> inverse is 180°
            var out = [Float](repeating: 0, count: w * h)
            for y in 0..<h {
                for x in 0..<w {
                    out[((h - 1) - y) * w + ((w - 1) - x)] = values[y * w + x]
                }
            }
            return (w, h, out)
        case 3:
            // Forward was 90° CCW -> inverse is 90° CW: sensorW = h, sensorH = w
            let outW = h, outH = w
            var out = [Float](repeating: 0, count: outW * outH)
            for y in 0..<h {
                for x in 0..<w {
                    let sx = (h - 1) - y
                    let sy = x
                    out[sy * outW + sx] = values[y * w + x]
                }
            }
            return (outW, outH, out)
        default:
            return (w, h, values)
        }
    }

    private func extractFloatMap(from buffer: CVPixelBuffer) -> (width: Int, height: Int, values: [Float]) {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let w = CVPixelBufferGetWidth(buffer)
        let h = CVPixelBufferGetHeight(buffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        let format = CVPixelBufferGetPixelFormatType(buffer)
        guard let base = CVPixelBufferGetBaseAddress(buffer), w > 0, h > 0 else { return (0, 0, []) }
        var out = [Float](repeating: 0, count: w * h)
        if format == kCVPixelFormatType_OneComponent32Float || format == kCVPixelFormatType_DepthFloat32 {
            for y in 0..<h {
                let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float.self)
                for x in 0..<w { out[y * w + x] = row[x] }
            }
        } else if format == kCVPixelFormatType_OneComponent16Half || format == kCVPixelFormatType_DepthFloat16 {
            for y in 0..<h {
                let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float16.self)
                for x in 0..<w { out[y * w + x] = Float(row[x]) }
            }
        }
        return (w, h, out)
    }

    private func extractFloatMap(from array: MLMultiArray) -> (width: Int, height: Int, values: [Float]) {
        let shape = array.shape.map(\.intValue)
        guard shape.count >= 2 else { return (0, 0, []) }
        let h = shape[shape.count - 2], w = shape[shape.count - 1]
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
}

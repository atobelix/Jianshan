import Foundation
import CoreGraphics
import ImageIO
import Metal
import simd
import JianshanDomain

/// Hardware GPU capability detection shared across GeometryCore, GaussianEngine, and ReconstructionEngine.
public enum GPUCapability {
    /// True on Apple7+ GPUs (A14 Bionic / M1 and newer) supporting hardware SIMD-group reductions.
    public static let supportsApple7GPU: Bool = {
        MTLCreateSystemDefaultDevice()?.supportsFamily(.apple7) ?? false
    }()
}

/// Decoded sensor-aligned image buffers produced by `CaptureDatasetLoader`.
public struct DecodedCaptureFrame: Sendable {
    public let rgbBytes: [UInt8]
    public let rgbaBytes: [UInt8]
    public let lumaBytes: [UInt8]
    public let width: Int
    public let height: Int
    public let origWidth: Int
    public let origHeight: Int
}

public enum CaptureDatasetError: LocalizedError, Sendable {
    case missingManifest(URL)
    case imageDecodeFailed(String)
    case invalidBinaryPLY(String)

    public var errorDescription: String? {
        switch self {
        case .missingManifest(let url):
            return "未找到采集关键帧清单：\(url.lastPathComponent)"
        case .imageDecodeFailed(let name):
            return "无法解码关键帧图像：\(name)"
        case .invalidBinaryPLY(let reason):
            return "种子点云格式无效：\(reason)"
        }
    }
}

/// Single source of truth for reading capture manifests (`poses.jsonl` / `keyframes.json`),
/// decoding sensor-aligned keyframe images, scaling intrinsics, and binary PLY seed clouds.
public enum CaptureDatasetLoader {

    /// Loads `KeyframeMeta` records from `raw_capture/poses.jsonl` (canonical) or `keyframes.json`.
    public static func loadKeyframes(from captureDir: URL) throws -> [KeyframeMeta] {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601

        let parentDir = captureDir.deletingLastPathComponent()
        let jsonlCandidates = [
            parentDir.appendingPathComponent("poses.jsonl"),
            captureDir.appendingPathComponent("poses.jsonl"),
            captureDir.appendingPathComponent("raw_capture/poses.jsonl")
        ]
        for url in jsonlCandidates where FileManager.default.fileExists(atPath: url.path) {
            let content = try String(contentsOf: url, encoding: .utf8)
            let parsed = content
                .components(separatedBy: .newlines)
                .filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
                .compactMap { line -> KeyframeMeta? in
                    guard let data = line.data(using: .utf8) else { return nil }
                    return try? decoder.decode(KeyframeMeta.self, from: data)
                }
            if !parsed.isEmpty { return parsed }
        }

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

        throw CaptureDatasetError.missingManifest(jsonlCandidates[0])
    }

    /// Resolves the on-disk image URL for a `KeyframeMeta` inside a project or capture directory.
    public static func resolveImageURL(for meta: KeyframeMeta, in captureDir: URL) -> URL {
        let parentDir = captureDir.deletingLastPathComponent()
        let candidates = [
            captureDir.appendingPathComponent(meta.imageFilename),
            captureDir.appendingPathComponent("frames").appendingPathComponent(meta.imageFilename),
            parentDir.appendingPathComponent("frames").appendingPathComponent(meta.imageFilename),
            captureDir.appendingPathComponent("raw_capture/frames").appendingPathComponent(meta.imageFilename),
            captureDir.appendingPathComponent("images").appendingPathComponent(meta.imageFilename),
            captureDir.appendingPathComponent("raw_capture/images").appendingPathComponent(meta.imageFilename)
        ]
        for url in candidates where FileManager.default.fileExists(atPath: url.path) {
            return url
        }
        return candidates[0]
    }

    /// Decodes a keyframe image in raw sensor orientation (`CreateThumbnailWithTransform: false`)
    /// so pixel coordinates remain strictly aligned with `ARKit` `camera.intrinsics`.
    public static func decodeFrame(at url: URL, targetLongSide: Int) throws -> DecodedCaptureFrame {
        try autoreleasepool {
            guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
                  let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
                  let origW = props[kCGImagePropertyPixelWidth] as? Int,
                  let origH = props[kCGImagePropertyPixelHeight] as? Int,
                  origW > 0, origH > 0 else {
                throw CaptureDatasetError.imageDecodeFailed(url.lastPathComponent)
            }

            let thumbOpts: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: false,
                kCGImageSourceThumbnailMaxPixelSize: max(64, targetLongSide)
            ]
            guard let cgImg = CGImageSourceCreateThumbnailAtIndex(src, 0, thumbOpts as CFDictionary) else {
                throw CaptureDatasetError.imageDecodeFailed(url.lastPathComponent)
            }
            let w = cgImg.width
            let h = cgImg.height
            var rgba = [UInt8](repeating: 0, count: w * h * 4)
            let colorSpace = CGColorSpaceCreateDeviceRGB()
            guard let ctx = CGContext(
                data: &rgba, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
            ) else {
                throw CaptureDatasetError.imageDecodeFailed(url.lastPathComponent)
            }
            ctx.draw(cgImg, in: CGRect(x: 0, y: 0, width: w, height: h))

            var rgb = [UInt8](repeating: 0, count: w * h * 3)
            var luma = [UInt8](repeating: 0, count: w * h)
            for i in 0..<(w * h) {
                let r = rgba[i * 4 + 0]
                let g = rgba[i * 4 + 1]
                let b = rgba[i * 4 + 2]
                rgb[i * 3 + 0] = r
                rgb[i * 3 + 1] = g
                rgb[i * 3 + 2] = b
                luma[i] = UInt8(clamping: (77 * Int(r) + 150 * Int(g) + 29 * Int(b)) >> 8)
            }
            return DecodedCaptureFrame(
                rgbBytes: rgb,
                rgbaBytes: rgba,
                lumaBytes: luma,
                width: w,
                height: h,
                origWidth: origW,
                origHeight: origH
            )
        }
    }

    public static func scaledIntrinsics(
        raw: [Float],
        origW: Int, origH: Int,
        scaledW: Int, scaledH: Int
    ) -> Intrinsics {
        let base: Intrinsics
        if raw.count >= 9 && raw[0] > 10 && raw[4] > 10 {
            base = (fx: raw[0], fy: raw[4], cx: raw[6], cy: raw[7])
        } else {
            let f = Float(max(origW, origH)) * 0.85
            base = (fx: f, fy: f, cx: Float(origW) * 0.5, cy: Float(origH) * 0.5)
        }
        return PoseConversion.scaledIntrinsics(
            fx: base.fx, fy: base.fy, cx: base.cx, cy: base.cy,
            originalWidth: max(origW, 1), originalHeight: max(origH, 1),
            scaledWidth: max(scaledW, 1), scaledHeight: max(scaledH, 1)
        )
    }

    public static func matrix4x4(fromColumnMajor16 arr: [Float]) -> simd_float4x4 {
        guard arr.count == 16 else { return matrix_identity_float4x4 }
        return simd_float4x4(
            SIMD4<Float>(arr[0], arr[1], arr[2], arr[3]),
            SIMD4<Float>(arr[4], arr[5], arr[6], arr[7]),
            SIMD4<Float>(arr[8], arr[9], arr[10], arr[11]),
            SIMD4<Float>(arr[12], arr[13], arr[14], arr[15])
        )
    }

    /// Writes a canonical 15-byte/vertex `binary_little_endian` PLY (`float x, y, z; uchar red, green, blue`).
    public static func writeBinaryPointCloudPLY(
        positions: [SIMD3<Float>],
        colors: [SIMD3<UInt8>],
        to url: URL
    ) throws {
        let count = min(positions.count, colors.count)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var data = Data()
        let header = """
        ply
        format binary_little_endian 1.0
        element vertex \(count)
        property float x
        property float y
        property float z
        property uchar red
        property uchar green
        property uchar blue
        end_header\n
        """
        data.append(contentsOf: header.utf8)
        data.reserveCapacity(data.count + count * 15)
        for i in 0..<count {
            var x = positions[i].x
            var y = positions[i].y
            var z = positions[i].z
            withUnsafeBytes(of: &x) { data.append(contentsOf: $0) }
            withUnsafeBytes(of: &y) { data.append(contentsOf: $0) }
            withUnsafeBytes(of: &z) { data.append(contentsOf: $0) }
            data.append(colors[i].x)
            data.append(colors[i].y)
            data.append(colors[i].z)
        }
        try data.write(to: url, options: .atomic)
    }

    /// Reads a 15-byte/vertex `binary_little_endian` PLY written by `writeBinaryPointCloudPLY`.
    public static func readBinaryPointCloudPLY(
        from url: URL
    ) throws -> (positions: [SIMD3<Float>], colors: [SIMD3<UInt8>]) {
        let data = try Data(contentsOf: url)
        guard let marker = "end_header\n".data(using: .utf8),
              let range = data.range(of: marker) else {
            throw CaptureDatasetError.invalidBinaryPLY("缺少 end_header 标记")
        }
        let headerStr = String(decoding: data[..<range.upperBound], as: UTF8.self)
        guard headerStr.contains("format binary_little_endian 1.0") else {
            throw CaptureDatasetError.invalidBinaryPLY("仅支持 binary_little_endian 1.0 格式")
        }
        var vertexCount = 0
        for line in headerStr.split(separator: "\n") {
            let parts = line.split(separator: " ")
            if parts.count == 3 && parts[0] == "element" && parts[1] == "vertex" {
                vertexCount = Int(parts[2]) ?? 0
            }
        }
        guard vertexCount > 0 else {
            throw CaptureDatasetError.invalidBinaryPLY("顶点数为 0")
        }
        let strideBytes = 15
        let payloadStart = range.upperBound
        guard data.count >= payloadStart + vertexCount * strideBytes else {
            throw CaptureDatasetError.invalidBinaryPLY("二进制数据长度不足")
        }
        var positions: [SIMD3<Float>] = []
        var colors: [SIMD3<UInt8>] = []
        positions.reserveCapacity(vertexCount)
        colors.reserveCapacity(vertexCount)
        data.withUnsafeBytes { raw in
            let base = raw.baseAddress!.advanced(by: payloadStart)
            for i in 0..<vertexCount {
                let ptr = base.advanced(by: i * strideBytes)
                var x: Float = 0, y: Float = 0, z: Float = 0
                memcpy(&x, ptr, 4)
                memcpy(&y, ptr.advanced(by: 4), 4)
                memcpy(&z, ptr.advanced(by: 8), 4)
                let r = ptr.load(fromByteOffset: 12, as: UInt8.self)
                let g = ptr.load(fromByteOffset: 13, as: UInt8.self)
                let b = ptr.load(fromByteOffset: 14, as: UInt8.self)
                positions.append(SIMD3<Float>(x, y, z))
                colors.append(SIMD3<UInt8>(r, g, b))
            }
        }
        return (positions, colors)
    }
}

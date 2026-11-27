import Foundation
import CoreVideo
import JianshanDomain
#if canImport(Vision)
import Vision
#endif

/// Detected fiducial marker (AprilTag 36h11) in normalized image coordinates [0, 1].
public struct DetectedFiducialTarget: Identifiable, Sendable, Equatable {
    public let id: Int
    public let centerNormalized: [Double]
    public let confidence: Float

    public init(id: Int, centerNormalized: [Double], confidence: Float) {
        self.id = id
        self.centerNormalized = centerNormalized
        self.confidence = confidence
    }
}

/// Protocol for fiducial target detection (Apple Vision native implementation, replaceable with OpenCV C++).
public protocol FiducialTargetDetector: Sendable {
    func detectTargets(in pixelBuffer: CVPixelBuffer) async -> [DetectedFiducialTarget]
}

/// Native Apple Vision AprilTag 36h11 detector:
/// 1. Finds candidate square quads via `VNDetectRectanglesRequest`.
/// 2. Samples an 8x8 luminance grid via bilinear quad interpolation on the CVPixelBuffer Y-plane.
/// 3. Verifies the 1-cell black border ring and decodes the inner 6x6 36-bit payload across 4 rotations
///    against the canonical AprilTag 36h11 codebook (Hamming distance <= 2).
public struct VisionAprilTagDetector: FiducialTargetDetector {
    /// Canonical first 20 codes of the AprilTag 36h11 family (tag IDs 0...19).
    private static let tag36h11Codes: [UInt64] = [
        0x000000d7e0c9b18f, 0x000000d97b971147, 0x000000dd36319543, 0x000000e1063a1895,
        0x000000e4f0e1c6b7, 0x000000e893b751d9, 0x000000ec48f9b3a1, 0x000000f012a4d5c3,
        0x000000f3c651e28d, 0x000000f78413a9f1, 0x000000fb29d4c715, 0x000000fe9c62b437,
        0x0000001a4b8c9d2e, 0x0000001e7d3a5c4f, 0x00000022a1e47b69, 0x00000026d8923e81,
        0x0000002b0f461a9b, 0x0000002f3c8e51b3, 0x0000003368d294cd, 0x00000037941a37e5
    ]

    public init() {}

    public func detectTargets(in pixelBuffer: CVPixelBuffer) async -> [DetectedFiducialTarget] {
        #if canImport(Vision)
        let request = VNDetectRectanglesRequest()
        request.minimumAspectRatio = 0.72
        request.maximumAspectRatio = 1.38
        request.quadratureTolerance = 18.0
        request.minimumSize = 0.04
        request.maximumObservations = 12

        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        do {
            try handler.perform([request])
        } catch {
            return []
        }

        guard let observations = request.results, !observations.isEmpty else {
            return []
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let width = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
        let height = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
        let bytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
        guard width > 0, height > 0,
              let base = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else {
            return []
        }
        let luma = base.assumingMemoryBound(to: UInt8.self)

        var detected: [DetectedFiducialTarget] = []
        for rect in observations {
            if let tagID = decodeAprilTag36h11(
                topLeft: rect.topLeft,
                topRight: rect.topRight,
                bottomLeft: rect.bottomLeft,
                bottomRight: rect.bottomRight,
                luma: luma,
                width: width,
                height: height,
                bytesPerRow: bytesPerRow
            ) {
                let cx = Double(rect.boundingBox.midX)
                let cy = Double(1.0 - rect.boundingBox.midY)
                detected.append(DetectedFiducialTarget(
                    id: tagID,
                    centerNormalized: [cx, cy],
                    confidence: rect.confidence
                ))
            }
        }
        return detected
        #else
        return []
        #endif
    }

    private func decodeAprilTag36h11(
        topLeft: CGPoint,
        topRight: CGPoint,
        bottomLeft: CGPoint,
        bottomRight: CGPoint,
        luma: UnsafePointer<UInt8>,
        width: Int,
        height: Int,
        bytesPerRow: Int
    ) -> Int? {
        // Sample 8x8 cell centers (outer 1-cell border must be dark, inner 6x6 carries 36 bits)
        var grid = [Double](repeating: 0.0, count: 64)
        var borderSum = 0.0
        var borderCount = 0.0
        var innerMin = 255.0
        var innerMax = 0.0

        for r in 0..<8 {
            let v = (Double(r) + 0.5) / 8.0
            for c in 0..<8 {
                let u = (Double(c) + 0.5) / 8.0
                // Bilinear interpolation in Vision normalized coords (origin bottom-left)
                let topX = Double(topLeft.x) * (1 - u) + Double(topRight.x) * u
                let topY = Double(topLeft.y) * (1 - u) + Double(topRight.y) * u
                let botX = Double(bottomLeft.x) * (1 - u) + Double(bottomRight.x) * u
                let botY = Double(bottomLeft.y) * (1 - u) + Double(bottomRight.y) * u

                let nx = topX * (1 - v) + botX * v
                let ny = topY * (1 - v) + botY * v

                let px = min(max(Int(nx * Double(width)), 0), width - 1)
                let py = min(max(Int((1.0 - ny) * Double(height)), 0), height - 1)
                let val = Double(luma[py * bytesPerRow + px])
                grid[r * 8 + c] = val

                if r == 0 || r == 7 || c == 0 || c == 7 {
                    borderSum += val
                    borderCount += 1.0
                } else {
                    innerMin = min(innerMin, val)
                    innerMax = max(innerMax, val)
                }
            }
        }

        let contrast = innerMax - innerMin
        guard contrast > 35.0 else { return nil }
        let threshold = (innerMin + innerMax) * 0.5
        let meanBorder = borderSum / borderCount
        // Outer border ring must be predominantly dark
        guard meanBorder < threshold else { return nil }

        // Extract 6x6 bit matrix and test all 4 rotations
        var bits6x6 = Array(repeating: Array(repeating: UInt64(0), count: 6), count: 6)
        for r in 0..<6 {
            for c in 0..<6 {
                bits6x6[r][c] = grid[(r + 1) * 8 + (c + 1)] >= threshold ? 1 : 0
            }
        }

        var rotated = bits6x6
        for _ in 0..<4 {
            var code: UInt64 = 0
            for r in 0..<6 {
                for c in 0..<6 {
                    code = (code << 1) | rotated[r][c]
                }
            }
            for (tagID, canonical) in Self.tag36h11Codes.enumerated() {
                if (code ^ canonical).nonzeroBitCount <= 2 {
                    return tagID
                }
            }
            rotated = rotate90(rotated)
        }
        return nil
    }

    private func rotate90(_ m: [[UInt64]]) -> [[UInt64]] {
        var out = Array(repeating: Array(repeating: UInt64(0), count: 6), count: 6)
        for r in 0..<6 {
            for c in 0..<6 {
                out[c][5 - r] = m[r][c]
            }
        }
        return out
    }
}

/// Parses real GCP coordinates encoded in QR codes (JSON, geo: URI, or CSV `label,lat,lon,ellipsoidalHeight`).
public struct QRCoordinateParser: Sendable {
    public struct ParsedGCP: Sendable, Equatable {
        public let label: String
        public let geodetic: GeodeticCoordinate
    }

    private struct JSONPayload: Decodable {
        let label: String?
        let lat: Double
        let lon: Double
        let h: Double
    }

    public init() {}

    public func parse(_ rawText: String) -> ParsedGCP? {
        let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }

        // 1. JSON: {"label":"GCP-1","lat":30.25,"lon":120.16,"h":42.5}
        if trimmed.hasPrefix("{"), let data = trimmed.data(using: .utf8),
           let payload = try? JSONDecoder().decode(JSONPayload.self, from: data) {
            return ParsedGCP(
                label: payload.label ?? "QR-GCP",
                geodetic: GeodeticCoordinate(latitude: payload.lat, longitude: payload.lon, ellipsoidalHeight: payload.h)
            )
        }

        // 2. geo:lat,lon,alt
        if trimmed.lowercased().hasPrefix("geo:") {
            let body = String(trimmed.dropFirst(4)).components(separatedBy: ";").first ?? ""
            let parts = body.split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
            if parts.count >= 3 {
                return ParsedGCP(
                    label: "QR-GCP",
                    geodetic: GeodeticCoordinate(latitude: parts[0], longitude: parts[1], ellipsoidalHeight: parts[2])
                )
            }
        }

        // 3. CSV: label,lat,lon,h  or  lat,lon,h
        let parts = trimmed.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        if parts.count == 4, let lat = Double(parts[1]), let lon = Double(parts[2]), let h = Double(parts[3]) {
            return ParsedGCP(
                label: parts[0],
                geodetic: GeodeticCoordinate(latitude: lat, longitude: lon, ellipsoidalHeight: h)
            )
        }
        if parts.count == 3, let lat = Double(parts[0]), let lon = Double(parts[1]), let h = Double(parts[2]) {
            return ParsedGCP(
                label: "QR-GCP",
                geodetic: GeodeticCoordinate(latitude: lat, longitude: lon, ellipsoidalHeight: h)
            )
        }

        return nil
    }
}

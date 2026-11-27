import Foundation
import JianshanDomain
#if canImport(UIKit)
import UIKit
#endif

public struct LASExportResult: Sendable, Equatable {
    public let url: URL
    public let writtenPoints: Int
    public let skippedPoints: Int

    public init(url: URL, writtenPoints: Int, skippedPoints: Int) {
        self.url = url
        self.writtenPoints = writtenPoints
        self.skippedPoints = skippedPoints
    }
}

/// Exporters for engineering deliverables: LAS 1.2 binary point cloud, DXF contours,
/// calibrated OBJ mesh, USDZ copy, and PDF accuracy report.
public struct TerrainExporters: Sendable {
    private let meshIO = TerrainMeshIO()

    public init() {}

    /// Writes a standard LAS 1.2 binary file (Point Data Record Format 2 with 16-bit RGB, 26 bytes/point).
    /// Non-finite (NaN/Inf) or Int32-quantization-overflowing points are safely skipped and counted.
    @discardableResult
    public func exportLAS12(
        points: [[Double]],
        colors: [[UInt8]] = [],
        to outputURL: URL
    ) throws -> LASExportResult {
        guard !points.isEmpty else {
            throw NSError(domain: "Jianshan.Export", code: 1, userInfo: [NSLocalizedDescriptionKey: "当前项目尚无点云或网格顶点可供导出，请先完成扫描或重建。"])
        }

        let hasRGB = colors.count == points.count
        let scale = 0.001 // 1 mm precision
        let maxAbsDelta = Double(Int32.max - 1) * scale

        // Pass 1: filter finite 3D coordinates and find baseline origin
        var finiteEntries: [(p: [Double], rgb: [UInt8])] = []
        finiteEntries.reserveCapacity(points.count)
        var skipped = 0

        for idx in points.indices {
            let p = points[idx]
            guard p.count == 3, p[0].isFinite, p[1].isFinite, p[2].isFinite else {
                skipped += 1
                continue
            }
            let rgb = (hasRGB && colors[idx].count == 3) ? colors[idx] : [180, 184, 180]
            finiteEntries.append((p, rgb))
        }

        guard let first = finiteEntries.first else {
            throw NSError(domain: "Jianshan.Export", code: 3, userInfo: [NSLocalizedDescriptionKey: "点云中不含有效的有限坐标点，无法导出 LAS。"])
        }

        // Use median-like anchor (first finite point) or finite min to guard against single 1e9 outlier collapsing all other points
        let anchorX = first.p[0]
        let anchorY = first.p[1]
        let anchorZ = first.p[2]

        var inRange: [(p: [Double], rgb: [UInt8])] = []
        inRange.reserveCapacity(finiteEntries.count)
        for entry in finiteEntries {
            if abs(entry.p[0] - anchorX) <= maxAbsDelta,
               abs(entry.p[1] - anchorY) <= maxAbsDelta,
               abs(entry.p[2] - anchorZ) <= maxAbsDelta {
                inRange.append(entry)
            } else {
                skipped += 1
            }
        }

        guard !inRange.isEmpty else {
            throw NSError(domain: "Jianshan.Export", code: 4, userInfo: [NSLocalizedDescriptionKey: "点云坐标跨度超出 LAS 1.2 毫米精度范围。"])
        }

        var minX = inRange[0].p[0], maxX = minX
        var minY = inRange[0].p[1], maxY = minY
        var minZ = inRange[0].p[2], maxZ = minZ
        for entry in inRange {
            minX = min(minX, entry.p[0]); maxX = max(maxX, entry.p[0])
            minY = min(minY, entry.p[1]); maxY = max(maxY, entry.p[1])
            minZ = min(minZ, entry.p[2]); maxZ = max(maxZ, entry.p[2])
        }

        // Pass 2: quantize safely within Int32 bounds
        struct QuantizedPoint {
            let xi: Int32; let yi: Int32; let zi: Int32
            let r: UInt16; let g: UInt16; let b: UInt16
        }
        var quantized: [QuantizedPoint] = []
        quantized.reserveCapacity(inRange.count)

        let int32MinD = Double(Int32.min)
        let int32MaxD = Double(Int32.max)
        for entry in inRange {
            let dx = ((entry.p[0] - minX) / scale).rounded()
            let dy = ((entry.p[1] - minY) / scale).rounded()
            let dz = ((entry.p[2] - minZ) / scale).rounded()
            guard dx.isFinite, dy.isFinite, dz.isFinite,
                  dx >= int32MinD, dx <= int32MaxD,
                  dy >= int32MinD, dy <= int32MaxD,
                  dz >= int32MinD, dz <= int32MaxD else {
                skipped += 1
                continue
            }
            quantized.append(QuantizedPoint(
                xi: Int32(dx), yi: Int32(dy), zi: Int32(dz),
                r: UInt16(entry.rgb[0]) << 8,
                g: UInt16(entry.rgb[1]) << 8,
                b: UInt16(entry.rgb[2]) << 8
            ))
        }

        guard !quantized.isEmpty else {
            throw NSError(domain: "Jianshan.Export", code: 4, userInfo: [NSLocalizedDescriptionKey: "点云坐标量化后无有效记录，无法导出 LAS。"])
        }

        var data = Data()
        data.reserveCapacity(227 + quantized.count * 26)

        func appendUInt16(_ v: UInt16) { var le = v.littleEndian; data.append(Data(bytes: &le, count: 2)) }
        func appendUInt32(_ v: UInt32) { var le = v.littleEndian; data.append(Data(bytes: &le, count: 4)) }
        func appendInt32(_ v: Int32) { var le = v.littleEndian; data.append(Data(bytes: &le, count: 4)) }
        func appendDouble(_ v: Double) { var bits = v.bitPattern.littleEndian; data.append(Data(bytes: &bits, count: 8)) }
        func appendFixedASCII(_ text: String, length: Int) {
            var bytes = Array(text.utf8.prefix(length))
            if bytes.count < length { bytes.append(contentsOf: repeatElement(0, count: length - bytes.count)) }
            data.append(contentsOf: bytes)
        }

        // Public Header Block (227 bytes for LAS 1.2)
        appendFixedASCII("LASF", length: 4)
        appendUInt16(0) // File Source ID
        appendUInt16(0) // Global Encoding
        appendUInt32(0); appendUInt16(0); appendUInt16(0)
        data.append(Data(count: 8)) // Project ID GUID
        data.append(contentsOf: [1, 2]) // Version 1.2
        appendFixedASCII("Jianshan iOS SpatialMapper", length: 32)
        appendFixedASCII("Jianshan 0.0.2", length: 32)
        let cal = Calendar.current
        let now = Date()
        appendUInt16(UInt16(cal.ordinality(of: .day, in: .year, for: now) ?? 1))
        appendUInt16(UInt16(cal.component(.year, from: now)))
        appendUInt16(227) // Header Size
        appendUInt32(227) // Offset to Point Data
        appendUInt32(0)   // Number of VLRs
        data.append(2)    // Point Data Format ID 2 (XYZ + 16-bit RGB)
        appendUInt16(26)  // Point Data Record Length (26 bytes)
        appendUInt32(UInt32(quantized.count))
        appendUInt32(UInt32(quantized.count))
        for _ in 0..<4 { appendUInt32(0) }
        appendDouble(scale); appendDouble(scale); appendDouble(scale)
        appendDouble(minX); appendDouble(minY); appendDouble(minZ)
        appendDouble(maxX); appendDouble(minX)
        appendDouble(maxY); appendDouble(minY)
        appendDouble(maxZ); appendDouble(minZ)

        for qp in quantized {
            appendInt32(qp.xi)
            appendInt32(qp.yi)
            appendInt32(qp.zi)
            appendUInt16(0)           // Intensity
            data.append(0b0000_1001)  // Return 1 of 1
            data.append(1)            // ASPRS Classification 1 (Unclassified)
            data.append(0)            // Scan Angle Rank
            data.append(0)            // User Data
            appendUInt16(0)           // Point Source ID
            appendUInt16(qp.r)        // Red (16-bit)
            appendUInt16(qp.g)        // Green (16-bit)
            appendUInt16(qp.b)        // Blue (16-bit)
        }

        try data.write(to: outputURL, options: .atomic)
        if skipped > 0 {
            JianshanLog.storage.warning("LAS export skipped \(skipped) invalid/out-of-range points; wrote \(quantized.count)")
        }
        return LASExportResult(url: outputURL, writtenPoints: quantized.count, skippedPoints: skipped)
    }

    /// Exports real contour polylines extracted from `mesh` into AutoCAD ASCII DXF format.
    public func exportDXFContours(
        from mesh: TerrainMesh,
        interval: Double,
        elevationAxis: Int = 2,
        to outputURL: URL
    ) throws -> URL {
        let polylines = meshIO.extractContours(from: mesh, interval: interval, elevationAxis: elevationAxis)
        guard !polylines.isEmpty else {
            throw NSError(domain: "Jianshan.Export", code: 2, userInfo: [NSLocalizedDescriptionKey: "当前网格高差不足以按 \(interval)m 等高距生成等高线，请调小等高距或先完成建模。"])
        }
        return try exportDXFPolylines(polylines, to: outputURL)
    }

    public func exportDXFPolylines(
        _ polylines: [(elevation: Double, vertices: [(Double, Double)])],
        to outputURL: URL
    ) throws -> URL {
        var lines: [String] = [
            "0", "SECTION",
            "2", "ENTITIES"
        ]
        for contour in polylines where contour.vertices.count >= 2 {
            lines.append(contentsOf: [
                "0", "LWPOLYLINE",
                "8", "CONTOURS",
                "90", "\(contour.vertices.count)",
                "70", "0",
                "38", String(format: "%.3f", contour.elevation)
            ])
            for (x, y) in contour.vertices {
                lines.append(contentsOf: [
                    "10", String(format: "%.4f", x),
                    "20", String(format: "%.4f", y)
                ])
            }
        }
        lines.append(contentsOf: [
            "0", "ENDSEC",
            "0", "EOF"
        ])
        let dxf = lines.joined(separator: "\n") + "\n"
        try dxf.write(to: outputURL, atomically: true, encoding: .utf8)
        return outputURL
    }

    public func exportOBJ(mesh: TerrainMesh, to outputURL: URL) throws -> URL {
        guard !mesh.vertices.isEmpty else {
            throw NSError(domain: "Jianshan.Export", code: 3, userInfo: [NSLocalizedDescriptionKey: "当前项目没有可导出的三维网格。"])
        }
        try meshIO.writeOBJ(mesh, to: outputURL)
        return outputURL
    }

    /// Generates an engineering accuracy report (PDF on iOS, plain text on non-UIKit test hosts).
    public func exportAccuracyReport(
        project: TerrainProject,
        calibration: CalibrationRecord,
        to outputURL: URL
    ) throws -> URL {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd HH:mm:ss"

        let summaryLines: [String] = [
            "见山 (Jianshan) 地形高程配准精度报告",
            "项目名称：\(project.name)",
            "生成时间：\(formatter.string(from: Date()))",
            "坐标参考系：\(project.crs.displayName)",
            "采集关键帧数：\(project.frameCount)",
            "精度状态：\(project.accuracyStatus.badgeText)",
            calibration.transform.map {
                String(format: "七参数尺度因子 s = %.6f | 整体 RMSE = %.4f m (%.2f cm)", $0.scale, $0.rmseMeters, $0.rmseMeters * 100.0)
            } ?? "尚未完成七参数配准解算",
            "",
            "控制点明细（GCPs）："
        ] + calibration.controlPoints.map { gcp in
            let coordStr: String
            if let p = gcp.projected {
                coordStr = String(format: "E=%.3f, N=%.3f, H=%.3f m", p.easting, p.northing, p.orthometricHeight)
            } else {
                coordStr = "未录入真实坐标"
            }
            let resStr = gcp.residualMeters.map { String(format: "残差 %.3f m", $0) } ?? "—"
            return "• \(gcp.label) [\(gcp.source.rawValue)] | \(coordStr) | \(resStr)"
        }

        #if canImport(UIKit)
        let pageRect = CGRect(x: 0, y: 0, width: 595, height: 842)
        let renderer = UIGraphicsPDFRenderer(bounds: pageRect)
        let pdfData = renderer.pdfData { ctx in
            ctx.beginPage()
            var y: CGFloat = 48
            for (idx, line) in summaryLines.enumerated() {
                let font: UIFont = idx == 0
                    ? .boldSystemFont(ofSize: 18)
                    : .monospacedSystemFont(ofSize: 11, weight: .regular)
                let attrs: [NSAttributedString.Key: Any] = [
                    .font: font,
                    .foregroundColor: UIColor.black
                ]
                line.draw(at: CGPoint(x: 42, y: y), withAttributes: attrs)
                y += idx == 0 ? 32 : 20
            }
        }
        try pdfData.write(to: outputURL, options: .atomic)
        #else
        try summaryLines.joined(separator: "\n").write(to: outputURL, atomically: true, encoding: .utf8)
        #endif
        return outputURL
    }
}

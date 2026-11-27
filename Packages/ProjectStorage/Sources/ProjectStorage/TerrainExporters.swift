import Foundation
import JianshanDomain
#if canImport(UIKit)
import UIKit
#endif

/// Exporters for engineering deliverables: LAS 1.2 binary point cloud, DXF contours,
/// calibrated OBJ mesh, USDZ copy, and PDF accuracy report.
public struct TerrainExporters: Sendable {
    private let meshIO = TerrainMeshIO()

    public init() {}

    /// Writes a standard LAS 1.2 binary file (Point Data Record Format 0, 20 bytes/point).
    public func exportLAS12(points: [[Double]], to outputURL: URL) throws -> URL {
        guard !points.isEmpty else {
            throw NSError(domain: "Jianshan.Export", code: 1, userInfo: [NSLocalizedDescriptionKey: "当前项目尚无点云或网格顶点可供导出，请先完成扫描或重建。"])
        }

        let xs = points.map { $0[0] }
        let ys = points.map { $0[1] }
        let zs = points.map { $0[2] }
        let minX = xs.min() ?? 0, maxX = xs.max() ?? 0
        let minY = ys.min() ?? 0, maxY = ys.max() ?? 0
        let minZ = zs.min() ?? 0, maxZ = zs.max() ?? 0

        let scale = 0.001 // 1 mm precision
        var data = Data()
        data.reserveCapacity(227 + points.count * 20)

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
        appendFixedASCII("Jianshan iOS TerrainMapper", length: 32)
        appendFixedASCII("Jianshan 1.0", length: 32)
        let cal = Calendar.current
        let now = Date()
        appendUInt16(UInt16(cal.ordinality(of: .day, in: .year, for: now) ?? 1))
        appendUInt16(UInt16(cal.component(.year, from: now)))
        appendUInt16(227) // Header Size
        appendUInt32(227) // Offset to Point Data
        appendUInt32(0)   // Number of VLRs
        data.append(0)    // Point Data Format ID 0
        appendUInt16(20)  // Point Data Record Length
        appendUInt32(UInt32(points.count))
        appendUInt32(UInt32(points.count))
        for _ in 0..<4 { appendUInt32(0) }
        appendDouble(scale); appendDouble(scale); appendDouble(scale)
        appendDouble(minX); appendDouble(minY); appendDouble(minZ)
        appendDouble(maxX); appendDouble(minX)
        appendDouble(maxY); appendDouble(minY)
        appendDouble(maxZ); appendDouble(minZ)

        for p in points {
            let xi = Int32(((p[0] - minX) / scale).rounded())
            let yi = Int32(((p[1] - minY) / scale).rounded())
            let zi = Int32(((p[2] - minZ) / scale).rounded())
            appendInt32(xi)
            appendInt32(yi)
            appendInt32(zi)
            appendUInt16(0)
            data.append(0b0000_1001)
            data.append(2) // ASPRS Ground class
            data.append(0)
            data.append(0)
            appendUInt16(0)
        }

        try data.write(to: outputURL, options: .atomic)
        return outputURL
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

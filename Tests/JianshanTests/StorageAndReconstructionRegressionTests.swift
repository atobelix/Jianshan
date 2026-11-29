import XCTest
import simd
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import JianshanDomain
import ProjectStorage
import ReconstructionEngine

final class StorageAndReconstructionRegressionTests: XCTestCase {

    func testLASExportSkipsNaNAndOutOfRangeWithoutTrapAndWritesFormat2RGB() throws {
        let exporters = TerrainExporters()
        let points: [[Double]] = [
            [1.0, 2.0, 3.0],
            [Double.nan, 0.0, 0.0],
            [1.5, 2.5, 3.5],
            [1e9, 0.0, 0.0],
            [2.0, 3.0, 4.0]
        ]
        let colors: [[UInt8]] = [
            [255, 10, 20],
            [0, 0, 0],
            [30, 200, 40],
            [0, 0, 0],
            [50, 60, 240]
        ]

        let outURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("las_regression_\(UUID().uuidString).las")
        defer { try? FileManager.default.removeItem(at: outURL) }

        let result = try exporters.exportLAS12(points: points, colors: colors, to: outURL)
        XCTAssertEqual(result.writtenPoints, 3)
        XCTAssertEqual(result.skippedPoints, 2)

        let bytes = try Data(contentsOf: outURL)
        // LAS 1.2 Header (227 bytes) + 3 records * 26 bytes (Format 2 with 16-bit RGB)
        XCTAssertEqual(bytes.count, 227 + 3 * 26)
        XCTAssertEqual(bytes[104], 2, "Point Data Format ID must be 2 (XYZ + RGB)")
        let recordLen = UInt16(bytes[105]) | (UInt16(bytes[106]) << 8)
        XCTAssertEqual(recordLen, 26)
    }

    func testSpatialReconstructionPipelineEngineIdentity() {
        let pipeline = SpatialReconstructionPipeline()
        XCTAssertTrue(pipeline.engineName.contains("3DGS"))
    }
    func testMeshPostProcessorPrunesFloatingShardsAndPreservesMainSurface() {
        // Main 5x5 connected grid (32 triangles) + 1 disconnected 1-triangle floating shard
        var verts: [[Double]] = []
        var tris: [(Int, Int, Int)] = []
        for gy in 0..<5 {
            for gx in 0..<5 {
                verts.append([Double(gx) * 0.1, Double(gy) * 0.1, -1.5])
            }
        }
        for gy in 0..<4 {
            for gx in 0..<4 {
                let i0 = gy * 5 + gx
                let i1 = i0 + 1
                let i2 = i0 + 5
                let i3 = i2 + 1
                tris.append((i0, i1, i2))
                tris.append((i1, i3, i2))
            }
        }
        // Floating 1-triangle noise shard far away
        let s0 = verts.count
        verts.append([5.0, 5.0, -5.0])
        verts.append([5.1, 5.0, -5.0])
        verts.append([5.0, 5.1, -5.0])
        tris.append((s0, s0 + 1, s0 + 2))

        let input = TerrainMesh(vertices: verts, triangles: tris)
        let cleaned = MeshPostProcessor.cleanAndSmooth(input, smoothingIterations: 2, minComponentTriangles: 4)
        XCTAssertEqual(cleaned.triangles.count, 32, "Isolated floating shard must be pruned")
    }
}

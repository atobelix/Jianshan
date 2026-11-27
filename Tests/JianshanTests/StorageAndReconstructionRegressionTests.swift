import XCTest
import simd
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

    func testSpatialTSDFVoxelBudgetEnforcedWithoutUnboundedGrowth() {
        let volume = SpatialTSDFVolume(voxelSize: 0.05, maxVoxelCount: 1_000)
        var points: [[Double]] = []
        var colors: [[UInt8]] = []
        points.reserveCapacity(2_500)
        colors.reserveCapacity(2_500)

        for ix in 0..<50 {
            for iy in 0..<50 {
                points.append([Double(ix) * 0.15, Double(iy) * 0.15, -2.0])
                colors.append([120, 160, 140])
            }
        }

        volume.integrate(points: points, colors: colors, cameraPosition: SIMD3<Float>(0, 0, 0))
        XCTAssertLessThanOrEqual(volume.allocatedVoxelCount, 1_000)
        XCTAssertGreaterThan(volume.allocatedVoxelCount, 0)
    }
}

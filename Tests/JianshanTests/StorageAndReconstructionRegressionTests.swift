import XCTest
import simd
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import SplatIO
import JianshanDomain
import GeometryCore
import ProjectStorage
import ReconstructionEngine
import RenderingEngine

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

    func testCaptureDatasetLoaderBinaryPLYRoundTrip() throws {
        let tmpPLY = FileManager.default.temporaryDirectory
            .appendingPathComponent("seed_cloud_\(UUID().uuidString).ply")
        defer { try? FileManager.default.removeItem(at: tmpPLY) }

        let positions: [SIMD3<Float>] = [
            SIMD3<Float>(0.1, -0.2, -1.5),
            SIMD3<Float>(0.4, 0.3, -1.8)
        ]
        let colors: [SIMD3<UInt8>] = [
            SIMD3<UInt8>(255, 128, 64),
            SIMD3<UInt8>(10, 200, 250)
        ]
        try CaptureDatasetLoader.writeBinaryPointCloudPLY(positions: positions, colors: colors, to: tmpPLY)
        let loaded = try CaptureDatasetLoader.readBinaryPointCloudPLY(from: tmpPLY)
        XCTAssertEqual(loaded.positions.count, 2)
        XCTAssertEqual(loaded.positions[0].x, 0.1, accuracy: 1e-6)
        XCTAssertEqual(loaded.positions[1].z, -1.8, accuracy: 1e-6)
        XCTAssertEqual(loaded.colors[0], SIMD3<UInt8>(255, 128, 64))
        XCTAssertEqual(loaded.colors[1], SIMD3<UInt8>(10, 200, 250))
    }
    func testPureMetalSurfaceSplatBuilderSPZRoundTripAlignsWithYUpWorld() async throws {
        let w = 24, h = 24
        let depths = [Float](repeating: 1.0, count: w * h)
        let conf = [Float](repeating: 0.9, count: w * h)
        var rgba = [UInt8](repeating: 255, count: w * h * 4)
        for i in 0..<(w * h) {
            rgba[i * 4 + 0] = 210
            rgba[i * 4 + 1] = 140
            rgba[i * 4 + 2] = 90
        }
        let view = PureMetalSurfaceSplatBuilder.VerifiedDepthView(
            width: w, height: h, fx: 24, fy: 24, cx: 12, cy: 12,
            cameraToWorld: matrix_identity_float4x4,
            depths: depths, confidence: conf, rgba: rgba
        )
        let tmpSPZ = FileManager.default.temporaryDirectory
            .appendingPathComponent("surface_splats_\(UUID().uuidString).spz")
        defer { try? FileManager.default.removeItem(at: tmpSPZ) }

        let count = try await PureMetalSurfaceSplatBuilder.buildAndWriteSPZ(
            views: [view], voxelSizeMeters: 0.01, maxSplats: 1000, to: tmpSPZ
        )
        XCTAssertGreaterThan(count, 20)

        let reader = try AutodetectSceneReader(tmpSPZ)
        let rawPoints = try await reader.readAll()
        XCTAssertEqual(rawPoints.count, count)

        let aligned = GaussianViewportController.unturnAboutZToYUp(rawPoints)
        // All points lie on the z = -1.0 plane in ARKit Y-up world coordinates
        for pt in aligned {
            XCTAssertEqual(pt.position.z, -1.0, accuracy: 0.015)
        }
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

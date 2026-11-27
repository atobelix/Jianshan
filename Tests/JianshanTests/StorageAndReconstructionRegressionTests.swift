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

    func testProjectiveTSDFConvergesToSingleLayerDespiteFrameDepthDrift() {
        let volume = SpatialTSDFVolume(voxelSize: 0.05)
        let w = 64, h = 64
        let rgb = [UInt8](repeating: 180, count: w * h * 4)

        // Two frames observe the same flat wall with an 8cm monocular depth drift (1.50m vs 1.58m)
        let frame1 = DepthMapFrame(
            width: w, height: h,
            depths: [Float](repeating: 1.50, count: w * h),
            rgbBytes: rgb,
            camToWorld: matrix_identity_float4x4,
            fx: 60, fy: 60, cx: 32, cy: 32
        )
        let frame2 = DepthMapFrame(
            width: w, height: h,
            depths: [Float](repeating: 1.58, count: w * h),
            rgbBytes: rgb,
            camToWorld: matrix_identity_float4x4,
            fx: 60, fy: 60, cx: 32, cy: 32
        )

        volume.integrateDepthMap(frame1, sampleStride: 2, frameWeight: 1.0)
        volume.integrateDepthMap(frame2, sampleStride: 2, frameWeight: 1.0)

        let rawMesh = volume.extractSurfaceNetsMesh(minConfidenceWeight: 1.2)
        XCTAssertGreaterThan(rawMesh.triangles.count, 10)
        let cleaned = MeshPostProcessor.cleanAndSmooth(rawMesh, smoothingIterations: 3)
        XCTAssertGreaterThan(cleaned.triangles.count, 10)

        // Verify all vertices converged tightly around a SINGLE surface near z = -1.54m (no double wall)
        let zs = cleaned.vertices.map { $0[2] }
        let zSpan = (zs.max() ?? 0) - (zs.min() ?? 0)
        XCTAssertLessThan(zSpan, 0.14, "Projective TSDF with wide truncation must converge to a single wall layer")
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

    func testMultiViewTextureBakerProducesValidPNGAndUVSidecar() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("baker_test_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        // Write a real 64x64 synthetic PNG keyframe
        let imgURL = tmpDir.appendingPathComponent("0001.png")
        let pixels = [UInt8](repeating: 200, count: 64 * 64 * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        let provider = try XCTUnwrap(CGDataProvider(data: Data(pixels) as CFData))
        let cgImg = try XCTUnwrap(CGImage(
            width: 64, height: 64, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 64 * 4,
            space: cs, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let dest = try XCTUnwrap(CGImageDestinationCreateWithURL(imgURL as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, cgImg, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))

        let kf = KeyframeMeta(
            index: 1,
            imageFilename: "0001.png",
            cameraTransform: [
                1, 0, 0, 0,
                0, 1, 0, 0,
                0, 0, 1, 0,
                0, 0, 0, 1
            ],
            intrinsics: [
                60, 0, 0,
                0, 60, 0,
                32, 32, 1
            ],
            gravityVector: [0, -1, 0],
            sharpnessScore: 100,
            angularVelocityRadPerSec: 0,
            estimatedOverlap: 1.0,
            focusLensPosition: 0.5
        )
        let mesh = TerrainMesh(
            vertices: [[-0.2, -0.2, -1.0], [0.2, -0.2, -1.0], [0.2, 0.2, -1.0], [-0.2, 0.2, -1.0]],
            triangles: [(0, 1, 2), (0, 2, 3)]
        )

        let texURL = tmpDir.appendingPathComponent("model_texture.png")
        let uvURL = tmpDir.appendingPathComponent("model_uv.bin")
        let result = MultiViewTextureBaker.bake(
            mesh: mesh,
            keyframes: [kf],
            framesDirectory: tmpDir,
            outputTextureURL: texURL,
            outputUVURL: uvURL,
            atlasSize: 256
        )
        let baked = try XCTUnwrap(result)
        XCTAssertEqual(baked.texturedTriangleCount, 2)
        XCTAssertTrue(FileManager.default.fileExists(atPath: texURL.path))
        let uvBytes = try Data(contentsOf: uvURL)
        XCTAssertEqual(uvBytes.count, 2 * 6 * MemoryLayout<Float>.stride)
    }
}

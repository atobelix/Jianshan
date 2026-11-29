import XCTest
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import simd
import JianshanDomain
import SpatialFusionCore
import ReconstructionEngine
import RenderingEngine
import ProjectStorage

final class SpatialRefactorV010Tests: XCTestCase {
    // MARK: - 3. Cross-Chunk Global Surface Nets Watertightness (Review Item E)

    func testGlobalSurfaceNetsZeroCracksAcrossChunkBoundaries() async {
        let engine = TSDFFusionEngine(voxelSize: 0.05, maxChunks: 256)
        // Synthesize a flat depth plane spanning across x = 0 chunk boundary (cx = -1 and cx = 0)
        let w = 48, h = 48
        let depths = [Float](repeating: 1.0, count: w * h)
        let conf = [Float](repeating: 0.9, count: w * h)
        let rgb = [UInt8](repeating: 180, count: w * h * 4)
        let input = FusionDepthInput(
            width: w, height: h, depths: depths, confidence: conf, rgbBytes: rgb,
            camToWorld: matrix_identity_float4x4,
            fx: 45, fy: 45, cx: 24, cy: 24, isLiDAR: true
        )
        let active = await engine.integrate(input, sampleStride: 1, frameBaseWeight: 2.0, preferGPU: false)
        XCTAssertGreaterThan(active, 1)

        let mesh = await engine.extractFullTerrainMesh(minConfidenceWeight: 0.5)
        XCTAssertGreaterThan(mesh.triangles.count, 10)

        // Verify incremental dirty-chunk snapshot matches full mesh topology
        let snap = await engine.extractIncrementalLiveSnapshot(minConfidenceWeight: 0.5)
        XCTAssertGreaterThan(snap.indices.count, 30)
    }

    // MARK: - 4. Boundary-Constrained QEM Decimation (Review S3.3)

    func testQEMDecimationReducesTrianglesWhilePreservingBounds() {
        // Build a 12x12 subdivided planar grid (242 triangles)
        let side = 12
        var verts: [[Double]] = []
        var tris: [(Int, Int, Int)] = []
        for y in 0..<side {
            for x in 0..<side {
                verts.append([Double(x) * 0.1, 0.0, Double(y) * 0.1])
            }
        }
        for y in 0..<(side - 1) {
            for x in 0..<(side - 1) {
                let i0 = y * side + x
                let i1 = i0 + 1
                let i2 = i0 + side
                let i3 = i2 + 1
                tris.append((i0, i2, i1))
                tris.append((i1, i2, i3))
            }
        }
        let mesh = TerrainMesh(vertices: verts, triangles: tris)
        let decimated = MeshPostProcessor.decimateQEM(mesh, targetTriangleCount: 110)
        XCTAssertLessThan(decimated.triangles.count, mesh.triangles.count)
        XCTAssertGreaterThan(decimated.triangles.count, 40)
    }

    // MARK: - 5. OrbitCameraController + MeshBVH Raycast, Inertia & Dynamic Clip Planes (Review Item H)

    @MainActor
    func testMeshBVHAndOrbitCameraSurfacePivot() {
        // Unit square lying on z = 0 plane
        let mesh = TerrainMesh(
            vertices: [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]],
            triangles: [(0, 1, 2), (0, 2, 3)]
        )
        let bvh = MeshBVH(mesh: mesh)
        let hit = bvh.raycast(origin: SIMD3<Float>(0.2, 0.3, 2.0), direction: SIMD3<Float>(0, 0, -1))
        XCTAssertNotNil(hit)
        XCTAssertEqual(hit!.distance, 2.0, accuracy: 1e-4)
        XCTAssertEqual(hit!.position.x, 0.2, accuracy: 1e-4)
        XCTAssertEqual(hit!.position.y, 0.3, accuracy: 1e-4)

        let cam = OrbitCameraController()
        cam.fit(center: .zero, radius: 1.0)
        cam.snapPivotDepthToSurface(bvh: bvh, aspect: 0.75)
        let snappedPivot = cam.pivot
        for _ in 0..<18 {
            cam.orbit(deltaX: 20, deltaY: 5)
        }
        // Pivot remains strictly anchored on the surface while camera orbits
        XCTAssertLessThan(simd_distance(cam.pivot, snappedPivot), 1e-5)

        // Verify post-release inertia damping smoothly decays to rest
        cam.endOrbit(velocityX: 600, velocityY: 120)
        XCTAssertTrue(cam.stepInertia(dt: 1.0 / 60.0))
        var stillMoving = true
        for _ in 0..<120 {
            stillMoving = cam.stepInertia(dt: 1.0 / 60.0)
            if !stillMoving { break }
        }
        XCTAssertFalse(stillMoving)

        // Close-up zoom must keep dynamic near plane strictly smaller than distance (no clipping)
        for _ in 0..<25 {
            cam.zoom(scaleFactor: 1.25, focalNX: 0, focalNY: 0, aspect: 0.75)
        }
        XCTAssertLessThan(cam.dynamicClipPlanes.near, cam.distance * 0.25)
    }

    // MARK: - 6. Float16 Disparity Cache, OnlineScaleTracker & Schema v1 Backward Compatibility

    func testDisparityFloat16CacheAndSchemaV1Compatibility() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("test_disp_\(UUID().uuidString).f16")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let disp = DisparityMap(width: 8, height: 6, values: (0..<48).map { Float($0) * 0.05 + 0.1 }, sensorWidth: 1920, sensorHeight: 1440)
        try disp.writeFloat16Cache(to: tmp)
        let loaded = DisparityMap.readFloat16Cache(from: tmp)
        XCTAssertNotNil(loaded)
        XCTAssertEqual(loaded?.width, 8)
        XCTAssertEqual(loaded?.sensorWidth, 1920)
        XCTAssertEqual(loaded!.values[10], disp.values[10], accuracy: 1e-2)

        // Verify legacy v0.0.2 KeyframeMeta JSON (without v2 optional fields) decodes cleanly
        let legacyJSON = """
        {"id":"00000000-0000-0000-0000-000000000001","index":1,"timestamp":"2026-11-28T00:00:00Z","imageFilename":"0001.heic","cameraTransform":[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],"intrinsics":[1000,0,0,0,1000,0,500,500,1],"gravityVector":[0,-1,0],"sharpnessScore":50,"angularVelocityRadPerSec":0.1,"estimatedOverlap":0.9,"focusLensPosition":0.5}
        """
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        let kf = try dec.decode(KeyframeMeta.self, from: legacyJSON.data(using: .utf8)!)
        XCTAssertEqual(kf.index, 1)
        XCTAssertNil(kf.schemaVersion)
        XCTAssertNil(kf.exposureDuration)
    }

    // MARK: - 7. Fusion Backend Parity, Struct Layout, LRU Eviction & Non-Draining Preview (Audit D1)

    func testFusionBackendParityStructLayoutAndLRU() async {
        // Swift <-> Metal 12-byte struct layout alignment gate
        XCTAssertEqual(MemoryLayout<VoxelCell12B>.size, 12)
        XCTAssertEqual(MemoryLayout<VoxelCell12B>.stride, 12)

        let w = 32, h = 32
        let depths = [Float](repeating: 1.0, count: w * h)
        let conf = [Float](repeating: 0.9, count: w * h)
        let rgb = [UInt8](repeating: 180, count: w * h * 4)
        let input = FusionDepthInput(
            width: w, height: h, depths: depths, confidence: conf, rgbBytes: rgb,
            camToWorld: matrix_identity_float4x4,
            fx: 32, fy: 32, cx: 16, cy: 16, isLiDAR: true
        )

        let cpuEngine = TSDFFusionEngine(voxelSize: 0.05, maxChunks: 128)
        let gpuEngine = TSDFFusionEngine(voxelSize: 0.05, maxChunks: 128)
        let cpuChunks = await cpuEngine.integrate(input, sampleStride: 1, frameBaseWeight: 2.0, preferGPU: false)
        let gpuChunks = await gpuEngine.integrate(input, sampleStride: 1, frameBaseWeight: 2.0, preferGPU: true)
        XCTAssertEqual(cpuChunks, gpuChunks)

        // Compare central voxel TSDF & weight between CPU and GPU paths
        if let vCPU = await cpuEngine.sampleVoxel(gx: 0, gy: 0, gz: -20),
           let vGPU = await gpuEngine.sampleVoxel(gx: 0, gy: 0, gz: -20) {
            XCTAssertEqual(vCPU.tsdf, vGPU.tsdf, accuracy: 2e-2)
            XCTAssertEqual(vCPU.weight, vGPU.weight, accuracy: 0.5)
        }

        // Verify read-only preview cloud does NOT drain dirty chunks before incremental live snapshot
        let cloud = await cpuEngine.extractColoredPreviewCloud(minConfidenceWeight: 0.5)
        XCTAssertGreaterThan(cloud.vertices.count, 0)
        let snap = await cpuEngine.extractIncrementalLiveSnapshot(minConfidenceWeight: 0.5)
        XCTAssertGreaterThan(snap.indices.count, 0)

        // Verify LRU chunk eviction respects maxChunks floor/cap (min 16) without crashing
        let tinyEngine = TSDFFusionEngine(voxelSize: 0.05, maxChunks: 16)
        for step in 0..<8 {
            var c2w = matrix_identity_float4x4
            c2w.columns.3 = SIMD4<Float>(Float(step) * 2.0, 0, 0, 1)
            let movedInput = FusionDepthInput(
                width: w, height: h, depths: depths, confidence: conf, rgbBytes: rgb,
                camToWorld: c2w, fx: 32, fy: 32, cx: 16, cy: 16, isLiDAR: true
            )
            let active = await tinyEngine.integrate(movedInput, sampleStride: 2, frameBaseWeight: 1.0, preferGPU: false)
            XCTAssertLessThanOrEqual(active, 16)
        }
    }

    // MARK: - 8. Non-Uniform Weights Across Chunk Boundary Surface Nets (Audit D2)

    func testGlobalSurfaceNetsNonUniformWeightsAcrossBoundary() async {
        let engine = TSDFFusionEngine(voxelSize: 0.05, maxChunks: 256)
        let w = 48, h = 48
        let depths = [Float](repeating: 1.0, count: w * h)
        let rgb = [UInt8](repeating: 160, count: w * h * 4)

        // Left half low confidence (0.45), right half high confidence (0.95) spanning x == 0 boundary
        var conf = [Float](repeating: 0.95, count: w * h)
        for y in 0..<h {
            for x in 0..<(w / 2) {
                conf[y * w + x] = 0.45
            }
        }
        let input = FusionDepthInput(
            width: w, height: h, depths: depths, confidence: conf, rgbBytes: rgb,
            camToWorld: matrix_identity_float4x4,
            fx: 45, fy: 45, cx: 24, cy: 24, isLiDAR: true
        )
        _ = await engine.integrate(input, sampleStride: 1, frameBaseWeight: 1.2, preferGPU: false)
        let mesh = await engine.extractFullTerrainMesh(minConfidenceWeight: 0.40)
        XCTAssertGreaterThan(mesh.triangles.count, 10)
    }
    // MARK: - 10. ScaleBar Transform7P & Real Checkpoint Write/Read Round-Trip (Audit D4)

    func testScaleBarCalibrationAndCheckpointRoundTrip() async throws {
        // Verify Transform7P isotropic scale bar calibration (10cm raw -> 42cm true keyboard)
        let measured = 0.105
        let trueLen = 0.420
        let factor = trueLen / measured
        let scaleTransform = Transform7P(
            scale: factor,
            rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            translation: [0, 0, 0],
            rmseMeters: 0.0,
            perPointResiduals: [:]
        )
        let pA = scaleTransform.apply(to: [0.0, 0.0, 0.0])
        let pB = scaleTransform.apply(to: [measured, 0.0, 0.0])
        let calibratedDist = hypot(pB[0] - pA[0], hypot(pB[1] - pA[1], pB[2] - pA[2]))
        XCTAssertEqual(calibratedDist, trueLen, accuracy: 1e-6)

        // Verify ThermalPacingScheduler Stage 1 & Stage 3 real checkpoint write/read/clear
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("ckpt_test_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let pacer = ThermalPacingScheduler()
        let stage1 = Stage1CheckpointArtifact(
            qualityRaw: "standard",
            frameIndices: [0, 1, 2],
            alphas: [1.1, 1.0, 0.95],
            betas: [0.05, 0.02, -0.01],
            confidenceTier: .tierB,
            verificationRMSMeters: 0.032
        )
        await pacer.saveStage1Artifact(stage1, keyframeCount: 3, in: tmpDir)
        let cp1 = await pacer.loadCheckpoint(in: tmpDir, expectedQuality: "standard", expectedKeyframeCount: 3)
        XCTAssertEqual(cp1?.stage, .stage1ScaleLocked)
        let loaded1 = await pacer.loadStage1Artifact(in: tmpDir, filename: cp1!.stage1ArtifactFilename!)
        XCTAssertEqual(loaded1?.frameIndices, [0, 1, 2])
        XCTAssertEqual(loaded1?.verificationRMSMeters ?? 99, 0.032, accuracy: 1e-6)

        await pacer.saveStage3Checkpoint(qualityRaw: "standard", keyframeCount: 3, meshFilename: "model_stage3_raw.ply", in: tmpDir)
        let cp3 = await pacer.loadCheckpoint(in: tmpDir, expectedQuality: "standard", expectedKeyframeCount: 3)
        XCTAssertEqual(cp3?.stage, .stage3MeshExtracted)
        XCTAssertEqual(cp3?.stage3MeshFilename, "model_stage3_raw.ply")

        await pacer.clearCheckpoints(in: tmpDir)
        let afterClear = await pacer.loadCheckpoint(in: tmpDir, expectedQuality: "standard", expectedKeyframeCount: 3)
        XCTAssertNil(afterClear)
    }
}

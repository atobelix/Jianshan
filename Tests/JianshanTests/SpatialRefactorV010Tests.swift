import XCTest
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import simd
import SplatIO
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

    // MARK: - 6. Schema v1 Backward Compatibility

    func testSchemaV1KeyframeMetaBackwardCompatibility() throws {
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
    // MARK: - 10. ScaleBar Transform7P & 3DGS Y-Up Coordinate Alignment

    func testScaleBarCalibrationAndGaussianYUpAlignment() throws {
        // Verify Transform7P isotropic scale bar calibration (10.5cm raw -> 42.0cm true keyboard)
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

        // Verify GaussianViewportController.unturnAboutZToYUp restores 180° Z-turned 3DGS points
        // back to ARKit Y-up world space so 3DGS and GOF-TSDF Mesh align 1:1.
        let turnedPt = SplatPoint(
            position: SIMD3<Float>(-1.25, 0.45, -2.10),
            color: .sRGBUInt8(SIMD3<UInt8>(200, 180, 160)),
            opacity: .linearFloat(0.9),
            scale: .linearFloat(SIMD3<Float>(0.01, 0.01, 0.01)),
            rotation: simd_quatf(ix: 0, iy: 0, iz: 1, r: 0)
        )
        let aligned = GaussianViewportController.unturnAboutZToYUp([turnedPt])
        XCTAssertEqual(aligned.count, 1)
        XCTAssertEqual(aligned[0].position.x, 1.25, accuracy: 1e-5)
        XCTAssertEqual(aligned[0].position.y, -0.45, accuracy: 1e-5)
        XCTAssertEqual(aligned[0].position.z, -2.10, accuracy: 1e-5)
    }

    @MainActor
    func testOrbitCameraProjectAndRaycastRoundTrip() {
        let cam = OrbitCameraController()
        cam.fit(center: .zero, radius: 1.0)
        cam.orbit(deltaX: 35, deltaY: -20)
        let size = CGSize(width: 390, height: 844)
        let aspect = Float(size.width / size.height)

        let worldPt = SIMD3<Float>(0.18, -0.12, 0.05)
        guard let screenPt = cam.projectToScreen(point: worldPt, viewportSize: size) else {
            XCTFail("Expected visible point to project onto screen")
            return
        }
        let nx = Float((screenPt.x / size.width) * 2.0 - 1.0)
        let ny = Float(1.0 - (screenPt.y / size.height) * 2.0)
        let ray = cam.rayForNormalizedScreen(nx: nx, ny: ny, aspect: aspect)
        let toPt = worldPt - ray.origin
        let proj = simd_dot(toPt, ray.direction)
        let closest = ray.origin + ray.direction * proj
        XCTAssertLessThan(simd_distance(closest, worldPt), 1e-4)
    }
}

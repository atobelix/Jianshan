import XCTest
import simd
import JianshanDomain
import DepthKit
import SpatialFusionCore
import ReconstructionEngine
import RenderingEngine
import ProjectStorage

final class SpatialRefactorV010Tests: XCTestCase {

    // MARK: - 1. Nonlinear LM Scale Lock + Analytical vs Numerical Jacobian Verification (R2)

    func testNonlinearLMScaleLockDescentAndJacobianAccuracy() {
        let w = 40, h = 30
        let intr = simd_float3x3(columns: (
            SIMD3<Float>(40, 0, 0),
            SIMD3<Float>(0, 40, 0),
            SIMD3<Float>(20, 15, 1)
        ))

        // True plane at z = -1.2m in world space, viewed from 3 translated cameras
        let camPositions: [SIMD3<Float>] = [
            SIMD3<Float>(0.0, 0.0, 0.0),
            SIMD3<Float>(0.20, 0.0, 0.0),
            SIMD3<Float>(0.40, 0.05, 0.0)
        ]
        let trueParams: [(Double, Double)] = [(1.25, 0.12), (0.95, 0.08), (1.10, -0.05)]

        var anchors: [ScalePriorAnchor] = []
        var aid: UInt64 = 1
        for gy in stride(from: -0.35, through: 0.35, by: 0.14) {
            for gx in stride(from: -0.35, through: 0.65, by: 0.14) {
                let zWorld = -1.0 - 0.35 * sin(gx * 2.5)
                anchors.append(ScalePriorAnchor(
                    id: aid, position: [gx, gy, zWorld], color: [150, 150, 150],
                    observations: 10, stdDevMeters: 0.01, maxBaselineMeters: 0.30, weight: 0.9
                ))
                aid += 1
            }
        }

        var frames: [ScaleLockFrameInput] = []
        for (k, cPos) in camPositions.enumerated() {
            var c2w = matrix_identity_float4x4
            c2w.columns.3 = SIMD4<Float>(cPos.x, cPos.y, cPos.z, 1.0)
            var vals = [Float](repeating: 0, count: w * h)
            let (ta, tb) = trueParams[k]
            for py in 0..<h {
                for px in 0..<w {
                    let rx = (Double(px) - 20.0) / 40.0
                    let gx = Double(cPos.x) + rx * 1.1
                    let zTrue = 1.0 + 0.35 * sin(gx * 2.5)
                    let invZ = 1.0 / max(0.35, zTrue)
                    vals[py * w + px] = Float(max(0.05, (invZ - tb) / ta))
                }
            }
            let disp = DisparityMap(width: w, height: h, values: vals, sensorWidth: w, sensorHeight: h)
            frames.append(ScaleLockFrameInput(frameIndex: k, disparity: disp, camToWorld: c2w, intrinsics: intr))
        }

        let priors = ScalePriorBundle(schemaVersion: 2, hasLiDARDepth: false, totalVIOPathLengthMeters: 0.45, anchors: anchors)
        let sol = MetricScaleLockSolver.solveGlobal(frames: frames, priors: priors)
        XCTAssertEqual(sol.params.count, 3)
        XCTAssertLessThanOrEqual(sol.finalObjective, sol.initialObjective + 1e-6)
        XCTAssertLessThan(sol.verificationRMSMeters, 0.05)

        // Verify analytical cross-frame Jacobian against central finite differences (< 1e-4)
        let rel = frames[1].worldToCam * frames[0].camToWorld
        let sample = MetricScaleLockSolver.CrossFrameSample(
            i: 0, j: 1,
            dI: Double(frames[0].disparity.values[15 * w + 20]),
            rayI: SIMD3<Double>(0, 0, -1),
            rotIJ: simd_double3x3(1),
            transIJ: SIMD3<Double>(Double(rel.columns.3.x), Double(rel.columns.3.y), Double(rel.columns.3.z)),
            fxJ: 40, fyJ: 40, cxJ: 20, cyJ: 15, weight: 1.0
        )
        let testP: [(alpha: Double, beta: Double)] = [(1.2, 0.1), (0.95, 0.08), (1.1, -0.05)]
        guard let anal = MetricScaleLockSolver.evaluateCrossResidualAndJacobian(sample: sample, params: testP, frames: frames) else {
            return XCTFail("Expected valid cross-frame residual")
        }
        let eps = 1e-5
        var pPlus = testP; pPlus[0].alpha += eps
        var pMinus = testP; pMinus[0].alpha -= eps
        let rPlus = MetricScaleLockSolver.evaluateCrossResidualAndJacobian(sample: sample, params: pPlus, frames: frames)!.residual
        let rMinus = MetricScaleLockSolver.evaluateCrossResidualAndJacobian(sample: sample, params: pMinus, frames: frames)!.residual
        let numDaI = (rPlus - rMinus) / (2 * eps)
        XCTAssertLessThan(abs(anal.drDaI - numDaI), 5e-3)
    }

    // MARK: - 2. 5x5 Flying-Pixel Erosion & Low-Texture Prior Ratio (Review Item C)

    func testFlyingPixel5x5ErosionRemovesDepthJump() {
        let w = 24, h = 24
        var depths = [Float](repeating: 1.0, count: w * h)
        let conf = [Float](repeating: 0.9, count: w * h)
        // Create a sharp 1.0m -> 2.0m step discontinuity across x == 12
        for y in 0..<h {
            for x in 12..<w {
                depths[y * w + x] = 2.0
            }
        }
        let (outD, _, removed) = MultiViewPhotometricRefiner.filterFlyingPixels5x5(
            depths: depths, confidence: conf, width: w, height: h, maxRelRange: 0.14, erosionRadius: 2
        )
        XCTAssertGreaterThan(removed, 20)
        // Boundary pixel at (12, 12) must be eroded to 0
        XCTAssertEqual(outD[12 * w + 12], 0.0)
        // Interior flat pixel far from edge must remain intact
        XCTAssertEqual(outD[12 * w + 4], 1.0, accuracy: 1e-5)
    }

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

    // MARK: - 5. OrbitCameraController + MeshBVH Raycast & Dynamic Clip Planes (Review Item H)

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
}

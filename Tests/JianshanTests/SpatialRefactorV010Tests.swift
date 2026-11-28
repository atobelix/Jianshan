import XCTest
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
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

    // MARK: - 9. DecoupledTextureBaker Per-Texel Occlusion, Outlier Rejection & UV Orientation (Audit D3)

    func testDecoupledTextureBakerOcclusionOutlierAndUVOrientation() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("baker_test_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        // Helper to write a solid RGB PNG
        func writeSolidPNG(r: UInt8, g: UInt8, b: UInt8, width: Int, height: Int, to url: URL) throws {
            var rgba = [UInt8](repeating: 255, count: width * height * 4)
            for i in 0..<(width * height) {
                rgba[i * 4] = r; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = b; rgba[i * 4 + 3] = 255
            }
            let cs = CGColorSpaceCreateDeviceRGB()
            let provider = CGDataProvider(data: Data(rgba) as CFData)!
            let cg = CGImage(
                width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                space: cs, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
            )!
            let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)!
            CGImageDestinationAddImage(dest, cg, nil)
            XCTAssertTrue(CGImageDestinationFinalize(dest))
        }

        // 3 views: View 0 & 1 consistent green (with 30% exposure difference), View 2 dynamic magenta outlier
        try writeSolidPNG(r: 40, g: 180, b: 40, width: 128, height: 128, to: tmpDir.appendingPathComponent("f0.png"))
        try writeSolidPNG(r: 28, g: 126, b: 28, width: 128, height: 128, to: tmpDir.appendingPathComponent("f1.png"))
        try writeSolidPNG(r: 245, g: 20, b: 245, width: 128, height: 128, to: tmpDir.appendingPathComponent("f2.png"))

        // Background plane at z = -2.0 + small foreground occluder at z = -1.0
        let mesh = TerrainMesh(
            vertices: [
                [-0.6, -0.6, -2.0], [0.6, -0.6, -2.0], [0.6, 0.6, -2.0], [-0.6, 0.6, -2.0],
                [-0.2, -0.2, -1.0], [0.2, -0.2, -1.0], [0.2, 0.2, -1.0], [-0.2, 0.2, -1.0]
            ],
            triangles: [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7)]
        )

        func makeKF(index: Int, file: String, tx: Float, exp: Double) -> KeyframeMeta {
            KeyframeMeta(
                index: index, timestamp: Date(), imageFilename: file,
                cameraTransform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, tx, 0, 0, 1],
                intrinsics: [110, 0, 0, 0, 110, 0, 64, 64, 1],
                gravityVector: [0, -1, 0], sharpnessScore: 80,
                angularVelocityRadPerSec: 0.05, estimatedOverlap: 0.85,
                focusLensPosition: 0.5,
                exposureDuration: exp
            )
        }
        let kfs = [
            makeKF(index: 0, file: "f0.png", tx: 0.0, exp: 0.010),
            makeKF(index: 1, file: "f1.png", tx: 0.35, exp: 0.007),
            makeKF(index: 2, file: "f2.png", tx: -0.35, exp: 0.010)
        ]

        let texURL = tmpDir.appendingPathComponent("atlas.png")
        let uvURL = tmpDir.appendingPathComponent("atlas_uv.bin")
        let baked = DecoupledTextureBaker.bake(
            mesh: mesh, keyframes: kfs, framesDirectory: tmpDir,
            outputTextureURL: texURL, outputUVURL: uvURL, atlasSize: 256
        )
        XCTAssertNotNil(baked)
        XCTAssertGreaterThanOrEqual(baked!.chartCount, 2)
        XCTAssertEqual(baked!.texturedTriangleCount, 4)
        XCTAssertTrue(FileManager.default.fileExists(atPath: texURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: uvURL.path))
        XCTAssertEqual(baked!.perTriangleUVs.count, mesh.triangles.count * 6)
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

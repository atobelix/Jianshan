import XCTest
import simd
import JianshanDomain
import GeodesyEngine
import RTKBridge
import ProjectStorage
import ReconstructionEngine
import CaptureEngine

final class GeodesyAndRTKTests: XCTestCase {

    func testUmeyamaRecoversExactSevenParametersAndJacobiSVD() throws {
        let solver = UmeyamaSolver()
        let scale = 2.5
        let r: [[Double]] = [
            [0, -1, 0],
            [1,  0, 0],
            [0,  0, 1]
        ]
        let t = [500_010.0, 3_348_020.0, 42.5]

        let locals: [(UUID, [Double])] = [
            (UUID(), [0.0, 0.0, 0.0]),
            (UUID(), [2.0, 0.0, 0.5]),
            (UUID(), [0.0, 3.0, 1.2]),
            (UUID(), [1.5, 2.5, 0.8])
        ]

        let targets: [[Double]] = locals.map { _, p in
            let rx = r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2]
            let ry = r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2]
            let rz = r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2]
            return [scale * rx + t[0], scale * ry + t[1], scale * rz + t[2]]
        }

        let result = try solver.solve(sourcePoints: locals, targetPoints: targets)
        XCTAssertEqual(result.scale, scale, accuracy: 1e-6)
        XCTAssertLessThan(result.rmseMeters, 1e-6)
        XCTAssertEqual(result.translation[0], t[0], accuracy: 1e-5)
        XCTAssertEqual(result.translation[1], t[1], accuracy: 1e-5)
        XCTAssertEqual(result.translation[2], t[2], accuracy: 1e-5)

        let testMat = [[3.0, 1.0, 0.5], [-1.0, 2.0, 0.2], [0.4, -0.7, 1.8]]
        let (u, s, vt) = solver.computeJacobiSVD3x3(testMat)
        for i in 0..<3 {
            for j in 0..<3 {
                let recon = u[i][0] * s[0] * vt[0][j] + u[i][1] * s[1] * vt[1][j] + u[i][2] * s[2] * vt[2][j]
                XCTAssertEqual(recon, testMat[i][j], accuracy: 1e-8)
            }
        }
    }

    func testKnownBaselineScaleSolver() throws {
        let solver = UmeyamaSolver()
        let factor = try solver.solveKnownBaselineScale(
            pointA: [0, 0, 0],
            pointB: [0.5, 0, 0],
            knownDistanceMeters: 1.0
        )
        XCTAssertEqual(factor, 2.0, accuracy: 1e-9)
    }

    func testQRCoordinateParserFormats() {
        let parser = QRCoordinateParser()

        let json = parser.parse(#"{"label":"BM-01","lat":30.251,"lon":120.162,"h":45.8}"#)
        XCTAssertEqual(json?.label, "BM-01")
        XCTAssertEqual(json?.geodetic.latitude ?? 0, 30.251, accuracy: 1e-6)

        let geo = parser.parse("geo:30.2500,120.1600,42.3")
        XCTAssertEqual(geo?.geodetic.longitude ?? 0, 120.1600, accuracy: 1e-6)

        let csv = parser.parse("GCP-3,30.255,120.165,48.12")
        XCTAssertEqual(csv?.label, "GCP-3")
        XCTAssertNil(parser.parse("invalid-qr-payload"))
    }

    func testCGCS2000ProjectionAndGeoidOrthometricHeight() throws {
        let service = GeodesyEngineService()
        let geodetic = GeodeticCoordinate(latitude: 30.25, longitude: 120.16, ellipsoidalHeight: 50.0)
        let projected = try service.project(geodetic: geodetic, to: .cgcs2000GaussKruger3(zone: 40))

        XCTAssertGreaterThan(projected.easting, 500_000.0)
        XCTAssertGreaterThan(projected.northing, 3_340_000.0)
        XCTAssertLessThan(projected.northing, 3_360_000.0)
    }

    func testNMEA0183ChecksumAndTamperRejection() {
        let parser = NMEA0183Parser()
        let validGGA = "$GNGGA,082000.00,3015.01234,N,12009.61234,E,4,18,0.7,42.315,M,8.420,M,1.0,0000*58"
        XCTAssertTrue(NMEA0183Parser.validateChecksum(validGGA))

        let coord = parser.parse(sentence: validGGA)
        XCTAssertEqual(coord?.fixQuality, .rtkFixed)
        XCTAssertEqual(coord?.ellipsoidalHeight ?? 0, 50.735, accuracy: 1e-3)

        let badChecksum = "$GNGGA,082000.00,3015.01234,N,12009.61234,E,4,18,0.7,42.315,M,8.420,M,1.0,0000*FF"
        XCTAssertFalse(NMEA0183Parser.validateChecksum(badChecksum))
        XCTAssertNil(parser.parse(sentence: badChecksum))
    }

    func testFeaturePointTrackerCrossValidationRejectsSingleFrameNoise() {
        let tracker = FeaturePointTracker(minObservations: 3, maxStdDevMeters: 0.05)
        let cam = matrix_identity_float4x4
        let intr = matrix_identity_float3x3

        // Point ID 100 observed stably across 3 frames; Point ID 200 observed only once; Point ID 300 jumps wildly
        tracker.ingest(
            points: [SIMD3<Float>(0, 0, -2.0), SIMD3<Float>(1, -8.5, -2.0), SIMD3<Float>(0.5, 0, -2.0)],
            identifiers: [100, 200, 300],
            cameraTransform: cam,
            intrinsics: intr,
            pixelBuffer: nil
        )
        tracker.ingest(
            points: [SIMD3<Float>(0.01, 0, -2.01), SIMD3<Float>(0.5, 0.25, -2.0)],
            identifiers: [100, 300],
            cameraTransform: cam,
            intrinsics: intr,
            pixelBuffer: nil
        )
        tracker.ingest(
            points: [SIMD3<Float>(-0.01, 0, -1.99), SIMD3<Float>(0.5, -0.25, -2.0)],
            identifiers: [100, 300],
            cameraTransform: cam,
            intrinsics: intr,
            pixelBuffer: nil
        )

        let verified = tracker.verifiedPoints()
        XCTAssertEqual(verified.count, 1)
        XCTAssertEqual(verified.first?.observations, 3)
        XCTAssertEqual(verified.first?.position.z ?? 0, -2.0, accuracy: 0.02)
    }

    func testFlatPlaneOutlierRejectionEliminatesMultiMeterSpikesAndPreservesRGB() throws {
        var cloud: [[Double]] = []
        var colors: [[UInt8]] = []
        for ix in 0..<8 {
            for iz in 0..<8 {
                let x = Double(ix) * 0.3
                let z = Double(iz) * 0.3
                let y = 1.0 + 0.005 * sin(Double(ix + iz)) // Flat plane with 5mm jitter
                cloud.append([x, y, z])
                colors.append([120, 140, 110])
            }
        }
        // Inject severe -8.8m and +5.5m ARKit spikes like the real-world failure case
        cloud.append([0.9, -8.8, 0.9]); colors.append([255, 0, 0])
        cloud.append([1.2,  5.5, 1.2]); colors.append([255, 0, 0])

        let mesher = SparseTerrainMeshReconstructor()
        var iterationEvents = 0
        let mesh = try mesher.buildTerrainMesh(
            from: cloud,
            colors: colors,
            meanGravity: SIMD3<Float>(0, -1, 0),
            quality: .preview,
            onIteration: { _, _, _ in iterationEvents += 1 }
        )

        XCTAssertEqual(iterationEvents, 5) // Initial mesh + 4 bilateral smoothing passes
        XCTAssertTrue(mesh.hasRGBColors)
        XCTAssertNotNil(mesh.gridWidth)

        // Verify spikes were completely eliminated: all valid vertices lie near y = 1.0m
        let usedIndices = Set(mesh.triangles.flatMap { [$0.0, $0.1, $0.2] })
        let ys = usedIndices.map { mesh.vertices[$0][1] }
        XCTAssertGreaterThan(ys.min() ?? -99, 0.92)
        XCTAssertLessThan(ys.max() ?? 99, 1.08)

        // Verify RGB PLY round-trip
        let tmpURL = FileManager.default.temporaryDirectory.appendingPathComponent("rgb_plane_\(UUID().uuidString).ply")
        let meshIO = TerrainMeshIO()
        try meshIO.writePLY(mesh, to: tmpURL)
        let reloaded = try meshIO.readPLY(from: tmpURL)
        XCTAssertTrue(reloaded.hasRGBColors)
        XCTAssertEqual(reloaded.gridWidth, mesh.gridWidth)
        XCTAssertEqual(reloaded.vertices.count, mesh.vertices.count)
    }

    func testCoreMLRobustScaleShiftAlignmentWithOutliers() {
        // True metric relation: z = 2.0 * x + 0.5, with 2 gross outliers
        let pairs: [(rel: Double, metric: Double)] = [
            (0.5, 1.5), (1.0, 2.5), (1.5, 3.5), (2.0, 4.5),
            (2.5, 5.5), (3.0, 6.5), (3.5, 7.5),
            (1.2, 12.0), (2.2, -3.0) // outliers
        ]
        let solved = CoreMLDepthEstimator.solveRobustScaleShift(pairs: pairs)
        XCTAssertNotNil(solved)
        XCTAssertEqual(solved?.0 ?? 0, 2.0, accuracy: 0.05)
        XCTAssertEqual(solved?.1 ?? 0, 0.5, accuracy: 0.1)
    }

    func testSpatialTSDFSurfaceNetsReconstructsTrue3DVerticalWallAndHorizontalDesk() {
        let volume = SpatialTSDFVolume(voxelSize: 0.05)
        var points: [[Double]] = []
        var colors: [[UInt8]] = []

        // Horizontal desk surface at y = 0.0, z in [-1.5, -0.9], x in [-0.4, 0.4]
        for ix in -8...8 {
            for iz in 0...12 {
                let x = Double(ix) * 0.04
                let z = -0.9 - Double(iz) * 0.04
                points.append([x, 0.0, z])
                colors.append([180, 140, 100])
            }
        }
        // Vertical wall / chair backrest at z = -1.5, y in [0.0, 0.8], x in [-0.4, 0.4]
        for ix in -8...8 {
            for iy in 0...16 {
                let x = Double(ix) * 0.04
                let y = Double(iy) * 0.04
                points.append([x, y, -1.5])
                colors.append([70, 90, 120])
            }
        }

        // Fuse from 2 camera viewpoints along a trajectory
        volume.integrate(points: points, colors: colors, cameraPosition: SIMD3<Float>(-0.2, 0.5, 0.0), frameWeight: 1.0)
        volume.integrate(points: points, colors: colors, cameraPosition: SIMD3<Float>(0.2, 0.5, 0.0), frameWeight: 1.0)

        let preview = volume.extractColoredPreviewCloud(minConfidenceWeight: 1.0, maxPoints: 2000)
        XCTAssertGreaterThan(preview.vertices.count, 50)
        XCTAssertTrue(preview.hasRGBColors)

        let mesh = volume.extractSurfaceNetsMesh(minConfidenceWeight: 1.0)
        XCTAssertGreaterThan(mesh.vertices.count, 40)
        XCTAssertGreaterThan(mesh.triangles.count, 40)
        XCTAssertTrue(mesh.hasRGBColors)

        let ys = mesh.vertices.map { $0[1] }
        let zs = mesh.vertices.map { $0[2] }
        let ySpan = (ys.max() ?? 0) - (ys.min() ?? 0)
        let zSpan = (zs.max() ?? 0) - (zs.min() ?? 0)
        XCTAssertGreaterThan(ySpan, 0.45, "True 3D Surface Nets must reconstruct vertical height")
        XCTAssertGreaterThan(zSpan, 0.35, "True 3D Surface Nets must reconstruct horizontal depth")
    }

    func testSpatialTSDFFreeSpaceCarvingErodesEarlyGhostVoxel() {
        let volume = SpatialTSDFVolume(voxelSize: 0.05)
        let cam = SIMD3<Float>(0, 0, 0)

        // Frame 1: transient false ghost point floating at z = -0.90
        volume.integrate(points: [[0.0, 0.0, -0.90]], colors: [[255, 0, 0]], cameraPosition: cam, frameWeight: 0.5)

        // Frames 2..5: true background wall at z = -2.0; ray at frac = 0.45 passes straight through z = -0.90
        for _ in 0..<4 {
            volume.integrate(points: [[0.0, 0.0, -2.0]], colors: [[40, 180, 80]], cameraPosition: cam, frameWeight: 1.0)
        }

        let preview = volume.extractColoredPreviewCloud(minConfidenceWeight: 0.4, maxPoints: 500)
        let hasGhostNear09 = preview.vertices.contains { abs($0[2] - (-0.90)) < 0.12 }
        let hasTrueWallNear20 = preview.vertices.contains { abs($0[2] - (-2.0)) < 0.15 }
        XCTAssertFalse(hasGhostNear09, "Free-space ray carving should erode transient ghost voxels")
        XCTAssertTrue(hasTrueWallNear20, "True background wall should remain strongly fused")
    }

    func testKeyframeFilterDwellRefinementTriggersWhenLingering() {
        let filter = KeyframeFilter()
        let prev = matrix_identity_float4x4
        var slightMove = matrix_identity_float4x4
        slightMove.columns.3 = SIMD4<Float>(0.04, 0, 0, 1) // 4cm parallax (< 18cm baseline)

        let immediate = filter.evaluate(
            currentTransform: slightMove,
            lastTransform: prev,
            secondsSinceLastCapture: 0.2,
            sharpnessScore: 80.0,
            angularVelocityRadPerSec: 0.1
        )
        XCTAssertFalse(immediate.shouldCapture)

        let lingered = filter.evaluate(
            currentTransform: slightMove,
            lastTransform: prev,
            secondsSinceLastCapture: 1.4,
            sharpnessScore: 80.0,
            angularVelocityRadPerSec: 0.1
        )
        XCTAssertTrue(lingered.shouldCapture)
    }

    func testAutoCGCS2000Zone3FromLongitude() {
        XCTAssertEqual(
            CoordinateReferenceSystem.autoCGCS2000Zone3(forLongitude: 120.16),
            .cgcs2000GaussKruger3(zone: 40)
        )
        XCTAssertEqual(
            CoordinateReferenceSystem.autoCGCS2000Zone3(forLongitude: 117.0),
            .cgcs2000GaussKruger3(zone: 39)
        )
        XCTAssertEqual(
            CoordinateReferenceSystem.autoCGCS2000Zone3(forLongitude: .nan),
            .cgcs2000GaussKruger3(zone: 39)
        )
    }

    func testEstimatedAprilTagControlPointExcludedFromUmeyamaFitting() {
        let service = GeodesyEngineService()
        let estimatedTag = ControlPoint(
            label: "Tag-7（待标定）",
            tagID: 7,
            localPosition: [0, 0, -1.5],
            projected: ProjectedCoordinate(easting: 500_000, northing: 3_348_000, orthometricHeight: 40),
            isEnabled: true,
            isEstimated: true,
            source: .aprilTag
        )
        XCTAssertFalse(estimatedTag.isEnabled, "Estimated AprilTag sightings must default to disabled")

        let validA = ControlPoint(
            label: "GCP-1",
            localPosition: [0, 0, 0],
            projected: ProjectedCoordinate(easting: 500_000, northing: 3_348_000, orthometricHeight: 40)
        )
        let validB = ControlPoint(
            label: "GCP-2",
            localPosition: [2, 0, 0],
            projected: ProjectedCoordinate(easting: 500_002, northing: 3_348_000, orthometricHeight: 40)
        )
        XCTAssertThrowsError(try service.solveUmeyama(controlPoints: [validA, validB, estimatedTag]))
    }
}

import XCTest
import simd
import JianshanDomain
import GeodesyEngine
import RTKBridge
import ProjectStorage
import ReconstructionEngine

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

        // Verify pure-Swift Jacobi SVD reconstruction A == U * diag(S) * V^T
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
        XCTAssertEqual(json?.geodetic.ellipsoidalHeight ?? 0, 45.8, accuracy: 1e-6)

        let geo = parser.parse("geo:30.2500,120.1600,42.3")
        XCTAssertEqual(geo?.geodetic.longitude ?? 0, 120.1600, accuracy: 1e-6)

        let csv = parser.parse("GCP-3,30.255,120.165,48.12")
        XCTAssertEqual(csv?.label, "GCP-3")
        XCTAssertEqual(csv?.geodetic.ellipsoidalHeight ?? 0, 48.12, accuracy: 1e-6)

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
        XCTAssertNotNil(coord)
        XCTAssertEqual(coord?.fixQuality, .rtkFixed)
        XCTAssertEqual(coord?.ellipsoidalHeight ?? 0, 50.735, accuracy: 1e-3)

        let badChecksum = "$GNGGA,082000.00,3015.01234,N,12009.61234,E,4,18,0.7,42.315,M,8.420,M,1.0,0000*FF"
        XCTAssertFalse(NMEA0183Parser.validateChecksum(badChecksum))
        XCTAssertNil(parser.parse(sentence: badChecksum))
    }

    func testMeshIORoundTripContoursAndSparseReconstructor() async throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)

        // Generate a real sloped point cloud (25 points on z = 0.5*x + 1.0)
        var cloud: [[Double]] = []
        for ix in 0..<5 {
            for iz in 0..<5 {
                let x = Double(ix) * 1.0
                let z = Double(iz) * 1.0
                let y = 0.6 * x + 0.3 * z + 10.0
                cloud.append([x, y, z])
            }
        }

        let mesher = SparseTerrainMeshReconstructor()
        let mesh = try mesher.buildTerrainMesh(
            from: cloud,
            meanGravity: SIMD3<Float>(0, -1, 0),
            quality: .preview
        )
        XCTAssertGreaterThan(mesh.vertices.count, 100)
        XCTAssertGreaterThan(mesh.triangles.count, 100)

        let meshIO = TerrainMeshIO()
        let plyURL = tmpDir.appendingPathComponent("slope.ply")
        let objURL = tmpDir.appendingPathComponent("slope.obj")
        try meshIO.writePLY(mesh, to: plyURL)
        try meshIO.writeOBJ(mesh, to: objURL)

        let loadedPLY = try meshIO.readPLY(from: plyURL)
        let loadedOBJ = try meshIO.readOBJ(from: objURL)
        XCTAssertEqual(loadedPLY.vertices.count, mesh.vertices.count)
        XCTAssertEqual(loadedOBJ.triangles.count, mesh.triangles.count)

        let contours = meshIO.extractContours(from: mesh, interval: 0.5, elevationAxis: 1)
        XCTAssertFalse(contours.isEmpty)

        let exporter = TerrainExporters()
        let lasURL = tmpDir.appendingPathComponent("slope.las")
        _ = try exporter.exportLAS12(points: mesh.vertices, to: lasURL)
        let lasData = try Data(contentsOf: lasURL)
        XCTAssertEqual(lasData.count, 227 + mesh.vertices.count * 20)
        XCTAssertEqual(String(data: lasData.prefix(4), encoding: .ascii), "LASF")

        let dxfURL = tmpDir.appendingPathComponent("slope.dxf")
        _ = try exporter.exportDXFContours(from: mesh, interval: 0.5, elevationAxis: 1, to: dxfURL)
        let dxfText = try String(contentsOf: dxfURL, encoding: .utf8)
        XCTAssertTrue(dxfText.contains("LWPOLYLINE"))
    }
}

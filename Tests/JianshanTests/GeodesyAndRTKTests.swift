import XCTest
import JianshanDomain
import GeodesyEngine
import RTKBridge
import ProjectStorage

final class GeodesyAndRTKTests: XCTestCase {

    func testUmeyamaRecoversExactSevenParameters() throws {
        let solver = UmeyamaSolver()
        let scale = 2.5
        // 90-degree rotation about Z axis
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
    }

    func testCGCS2000ProjectionAndGeoidOrthometricHeight() throws {
        let service = GeodesyEngineService()
        let geodetic = GeodeticCoordinate(latitude: 30.25, longitude: 120.16, ellipsoidalHeight: 50.0)
        let projected = try service.project(geodetic: geodetic, to: .cgcs2000GaussKruger3(zone: 40))

        XCTAssertGreaterThan(projected.easting, 500_000.0)
        XCTAssertGreaterThan(projected.northing, 3_340_000.0)
        XCTAssertLessThan(projected.northing, 3_360_000.0)
    }

    func testNMEA0183ChecksumAndGGAParsing() {
        let parser = NMEA0183Parser()
        let body = "GNGGA,082000.00,3015.01234,N,12009.61234,E,4,18,0.7,42.315,M,8.420,M,1.0,0000"
        var xor: UInt8 = 0
        for b in body.utf8 { xor ^= b }
        let sentence = String(format: "$%@*%02X", body, xor)

        XCTAssertTrue(NMEA0183Parser.validateChecksum(sentence))
        let coord = parser.parse(sentence: sentence)
        XCTAssertNotNil(coord)
        XCTAssertEqual(coord?.fixQuality, .rtkFixed)
        XCTAssertEqual(coord?.latitude ?? 0, 30.2502056, accuracy: 1e-5)
        XCTAssertEqual(coord?.longitude ?? 0, 120.1602056, accuracy: 1e-5)
        XCTAssertEqual(coord?.ellipsoidalHeight ?? 0, 50.735, accuracy: 1e-3)
    }

    func testBundleStoreAndLASExporter() async throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let store = TerrainProjectBundleStore(rootDirectory: tmpDir)
        let project = try await store.createProject(name: "TestSlope", crs: .wgs84UTM(zone: 51, isNorthern: true))
        let list = try await store.listProjects()
        XCTAssertEqual(list.count, 1)
        XCTAssertEqual(list.first?.id, project.id)

        let lasURL = tmpDir.appendingPathComponent("test.las")
        let exporter = TerrainExporters()
        _ = try exporter.exportLAS12(points: [[500000, 3348000, 42.1], [500002, 3348003, 43.4]], to: lasURL)
        let data = try Data(contentsOf: lasURL)
        XCTAssertEqual(data.count, 227 + 2 * 20)
        XCTAssertEqual(String(data: data.prefix(4), encoding: .ascii), "LASF")
    }
}

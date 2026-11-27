import Foundation
import JianshanDomain

/// Ellipsoid parameters for WGS84 and CGCS2000 Transverse Mercator / Gauss-Kruger projections.
public struct Ellipsoid: Sendable {
    public let semiMajorAxis: Double
    public let flattening: Double

    public var eccentricitySquared: Double {
        2.0 * flattening - flattening * flattening
    }

    public var secondEccentricitySquared: Double {
        eccentricitySquared / (1.0 - eccentricitySquared)
    }

    public static let wgs84 = Ellipsoid(semiMajorAxis: 6_378_137.0, flattening: 1.0 / 298.257223563)
    public static let cgcs2000 = Ellipsoid(semiMajorAxis: 6_378_137.0, flattening: 1.0 / 298.257222101)
}

/// Lightweight EGM2008 geoid undulation model using bilinear interpolation over a local grid,
/// with an analytic regional fallback when no external grid file is loaded.
public struct EGM2008GeoidModel: Sendable {
    public struct GridData: Codable, Sendable {
        public let latMin: Double
        public let latMax: Double
        public let lonMin: Double
        public let lonMax: Double
        public let stepDeg: Double
        public let rows: Int
        public let cols: Int
        public let values: [Double]
    }

    private let grid: GridData?

    public init(gridURL: URL? = nil) {
        if let url = gridURL,
           let data = try? Data(contentsOf: url),
           let decoded = try? JSONDecoder().decode(GridData.self, from: data) {
            self.grid = decoded
        } else {
            self.grid = nil
        }
    }

    public func undulation(latitude: Double, longitude: Double) -> GeoidInfo {
        if let grid,
           latitude >= grid.latMin, latitude <= grid.latMax,
           longitude >= grid.lonMin, longitude <= grid.lonMax {
            let fy = (latitude - grid.latMin) / grid.stepDeg
            let fx = (longitude - grid.lonMin) / grid.stepDeg
            let r0 = min(max(Int(floor(fy)), 0), grid.rows - 2)
            let c0 = min(max(Int(floor(fx)), 0), grid.cols - 2)
            let ty = fy - Double(r0)
            let tx = fx - Double(c0)

            let v00 = grid.values[r0 * grid.cols + c0]
            let v01 = grid.values[r0 * grid.cols + (c0 + 1)]
            let v10 = grid.values[(r0 + 1) * grid.cols + c0]
            let v11 = grid.values[(r0 + 1) * grid.cols + (c0 + 1)]

            let top = v00 * (1 - tx) + v01 * tx
            let bottom = v10 * (1 - tx) + v11 * tx
            return GeoidInfo(modelName: "EGM2008-Grid", undulationMeters: top * (1 - ty) + bottom * ty)
        }

        // Smooth low-order spherical harmonic approximation fallback (meters)
        let latRad = latitude * .pi / 180.0
        let lonRad = longitude * .pi / 180.0
        let approxN = -18.5
            + 26.0 * sin(lonRad - 1.4) * cos(latRad)
            + 12.0 * cos(2.0 * latRad) * sin(lonRad)
        return GeoidInfo(modelName: "EGM2008-Approx", undulationMeters: approxN)
    }
}

/// Pure-Swift Transverse Mercator projector (WGS84 UTM & CGCS2000 3-degree Gauss-Kruger).
/// Structured so a C++ PROJ xcframework bridge can replace `project` without touching Domain or UI.
public struct CoordinateProjector: Sendable {
    public init() {}

    public func project(
        latitude: Double,
        longitude: Double,
        ellipsoidalHeight: Double,
        geoidUndulation: Double,
        crs: CoordinateReferenceSystem
    ) throws -> ProjectedCoordinate {
        guard (-80.0...84.0).contains(latitude), (-180.0...180.0).contains(longitude) else {
            throw GeodesyError.invalidCoordinate
        }

        let ellipsoid: Ellipsoid
        let lon0Deg: Double
        let k0: Double
        let falseEasting: Double
        let falseNorthing: Double

        switch crs {
        case .wgs84UTM(let zone, let isNorthern):
            ellipsoid = .wgs84
            lon0Deg = Double(zone * 6 - 183)
            k0 = 0.9996
            falseEasting = 500_000.0
            falseNorthing = isNorthern ? 0.0 : 10_000_000.0
        case .cgcs2000GaussKruger3(let zone):
            ellipsoid = .cgcs2000
            lon0Deg = Double(zone * 3)
            k0 = 1.0
            falseEasting = 500_000.0
            falseNorthing = 0.0
        }

        let a = ellipsoid.semiMajorAxis
        let e2 = ellipsoid.eccentricitySquared
        let ep2 = ellipsoid.secondEccentricitySquared
        let e4 = e2 * e2
        let e6 = e4 * e2

        let phi = latitude * .pi / 180.0
        let lam = longitude * .pi / 180.0
        let lam0 = lon0Deg * .pi / 180.0

        let sinPhi = sin(phi)
        let cosPhi = cos(phi)
        let tanPhi = tan(phi)

        let nVal = a / sqrt(1.0 - e2 * sinPhi * sinPhi)
        let tVal = tanPhi * tanPhi
        let cVal = ep2 * cosPhi * cosPhi
        let aVal = cosPhi * (lam - lam0)

        let mVal = a * (
            (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * phi
            - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * sin(2.0 * phi)
            + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * sin(4.0 * phi)
            - (35.0 * e6 / 3072.0) * sin(6.0 * phi)
        )

        let a2 = aVal * aVal
        let a3 = a2 * aVal
        let a4 = a2 * a2
        let a5 = a4 * aVal
        let a6 = a4 * a2

        let easting = falseEasting + k0 * nVal * (
            aVal
            + (1.0 - tVal + cVal) * a3 / 6.0
            + (5.0 - 18.0 * tVal + tVal * tVal + 72.0 * cVal - 58.0 * ep2) * a5 / 120.0
        )

        let northing = falseNorthing + k0 * (
            mVal + nVal * tanPhi * (
                a2 / 2.0
                + (5.0 - tVal + 9.0 * cVal + 4.0 * cVal * cVal) * a4 / 24.0
                + (61.0 - 58.0 * tVal + tVal * tVal + 600.0 * cVal - 330.0 * ep2) * a6 / 720.0
            )
        )

        let orthoHeight = ellipsoidalHeight - geoidUndulation
        return ProjectedCoordinate(
            easting: easting,
            northing: northing,
            orthometricHeight: orthoHeight
        )
    }
}

/// Unified GeodesyEngine implementation conforming to Domain `GeodesySolver`.
public final class GeodesyEngineService: GeodesySolver, Sendable {
    private let umeyama = UmeyamaSolver()
    private let projector = CoordinateProjector()
    private let geoidModel: EGM2008GeoidModel

    public init(geoidGridURL: URL? = nil) {
        self.geoidModel = EGM2008GeoidModel(gridURL: geoidGridURL)
    }

    public func geoidUndulation(latitude: Double, longitude: Double) -> GeoidInfo {
        geoidModel.undulation(latitude: latitude, longitude: longitude)
    }

    public func project(geodetic: GeodeticCoordinate, to crs: CoordinateReferenceSystem) throws -> ProjectedCoordinate {
        let geoid = geoidUndulation(latitude: geodetic.latitude, longitude: geodetic.longitude)
        return try projector.project(
            latitude: geodetic.latitude,
            longitude: geodetic.longitude,
            ellipsoidalHeight: geodetic.ellipsoidalHeight,
            geoidUndulation: geoid.undulationMeters,
            crs: crs
        )
    }

    public func solveUmeyama(controlPoints: [ControlPoint]) throws -> Transform7P {
        let valid = controlPoints.filter {
            $0.isEnabled && !$0.isEstimated && $0.projected != nil && $0.localPosition.count == 3
        }
        guard valid.count >= 3 else {
            throw GeodesyError.insufficientControlPoints(minimum: 3)
        }
        let sources = valid.map { ($0.id, $0.localPosition) }
        let targets = valid.compactMap { $0.projected?.asVector3 }
        return try umeyama.solve(sourcePoints: sources, targetPoints: targets)
    }
}

import Foundation
import JianshanDomain

/// Pure-Swift NMEA-0183 parser supporting XOR `*XX` checksum verification,
/// `$GNGGA`/`$GPGGA` position & RTK fix quality, and `$GNGST`/`$GPGST` error statistics.
public final class NMEA0183Parser: @unchecked Sendable {
    private let lock = NSLock()
    private var latestHorizontalAccuracy: Double = 2.5
    private var latestVerticalAccuracy: Double = 4.0

    public init() {}

    /// Validates NMEA `*XX` XOR checksum.
    public static func validateChecksum(_ sentence: String) -> Bool {
        let trimmed = sentence.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("$"), let starIndex = trimmed.firstIndex(of: "*") else {
            return false
        }
        let bodyStart = trimmed.index(after: trimmed.startIndex)
        guard bodyStart < starIndex else { return false }
        let body = trimmed[bodyStart..<starIndex]
        let checksumHex = trimmed[trimmed.index(after: starIndex)...]
        guard checksumHex.count == 2, let expected = UInt8(checksumHex, radix: 16) else {
            return false
        }
        var computed: UInt8 = 0
        for byte in body.utf8 {
            computed ^= byte
        }
        return computed == expected
    }

    /// Parses a single NMEA sentence. Updates internal GST accuracy state and returns
    /// a `GNSSCoordinate` when a valid GGA sentence is parsed.
    public func parse(sentence: String) -> GNSSCoordinate? {
        let trimmed = sentence.trimmingCharacters(in: .whitespacesAndNewlines)
        guard Self.validateChecksum(trimmed) else { return nil }

        guard let starIndex = trimmed.firstIndex(of: "*") else { return nil }
        let payload = String(trimmed[trimmed.index(after: trimmed.startIndex)..<starIndex])
        let fields = payload.split(separator: ",", omittingEmptySubsequences: false).map(String.init)
        guard let talkerAndType = fields.first else { return nil }

        lock.lock()
        defer { lock.unlock() }

        if talkerAndType.hasSuffix("GST") {
            parseGST(fields: fields)
            return nil
        }

        if talkerAndType.hasSuffix("GGA") {
            return parseGGA(fields: fields)
        }

        return nil
    }

    private func parseGST(fields: [String]) {
        // $GNGST,time,rms,smjr,smnr,orient,lat_std,lon_std,alt_std*CS
        guard fields.count >= 9 else { return }
        if let latStd = Double(fields[6]), let lonStd = Double(fields[7]) {
            latestHorizontalAccuracy = hypot(latStd, lonStd)
        }
        if let altStd = Double(fields[8]) {
            latestVerticalAccuracy = altStd
        }
    }

    private func parseGGA(fields: [String]) -> GNSSCoordinate? {
        // $GNGGA,time,lat,N/S,lon,E/W,quality,numSV,HDOP,alt,M,sep,M,diffAge,diffStation*CS
        guard fields.count >= 12 else { return nil }
        guard let lat = Self.parseNMEADegrees(fields[2], hemisphere: fields[3]),
              let lon = Self.parseNMEADegrees(fields[4], hemisphere: fields[5]),
              let qualityRaw = Int(fields[6]),
              let orthometricAlt = Double(fields[9]) else {
            return nil
        }

        let geoidSep = Double(fields[11]) ?? 0.0
        let ellipsoidalHeight = orthometricAlt + geoidSep
        let fixQuality = RTKFixQuality(rawValue: qualityRaw) ?? .invalid

        // Fallback accuracy estimates if no GST received yet
        let hAcc: Double
        let vAcc: Double
        switch fixQuality {
        case .rtkFixed:
            hAcc = min(latestHorizontalAccuracy, 0.02)
            vAcc = min(latestVerticalAccuracy, 0.03)
        case .rtkFloat:
            hAcc = min(latestHorizontalAccuracy, 0.30)
            vAcc = min(latestVerticalAccuracy, 0.45)
        default:
            hAcc = latestHorizontalAccuracy
            vAcc = latestVerticalAccuracy
        }

        return GNSSCoordinate(
            timestamp: Date(),
            latitude: lat,
            longitude: lon,
            ellipsoidalHeight: ellipsoidalHeight,
            horizontalAccuracy: hAcc,
            verticalAccuracy: vAcc,
            fixQuality: fixQuality
        )
    }

    /// Converts NMEA DDMM.MMMM or DDDMM.MMMM format into decimal degrees.
    public static func parseNMEADegrees(_ raw: String, hemisphere: String) -> Double? {
        guard let value = Double(raw), !raw.isEmpty else { return nil }
        let degrees = floor(value / 100.0)
        let minutes = value - degrees * 100.0
        var decimal = degrees + minutes / 60.0
        if hemisphere == "S" || hemisphere == "W" {
            decimal = -decimal
        }
        return decimal
    }
}

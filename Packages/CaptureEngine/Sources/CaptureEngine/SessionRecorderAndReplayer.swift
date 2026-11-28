import Foundation
import JianshanDomain

/// Phase 0 evaluation & deterministic replay utility (RFC v2.0 §7.1).
/// Reads and writes versioned `scale_priors.bin`, `poses.jsonl` (Schema v1 & v2 compatible),
/// and per-frame diagnostic CSVs so offline algorithms can be replayed deterministically without live ARKit.
public enum SessionRecorderAndReplayer {
    public struct RecordedSession: Sendable {
        public let bundleURL: URL
        public let framesDirectory: URL
        public let depthsDirectory: URL
        public let keyframes: [KeyframeMeta]
        public let scalePriors: ScalePriorBundle
    }

    public static func writeScalePriors(_ bundle: ScalePriorBundle, to projectBundleURL: URL) throws {
        let rawDir = projectBundleURL.appendingPathComponent("raw_capture", isDirectory: true)
        try FileManager.default.createDirectory(at: rawDir, withIntermediateDirectories: true)
        let url = rawDir.appendingPathComponent("scale_priors.bin")
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(bundle)
        try data.write(to: url, options: .atomic)
    }

    public static func readScalePriors(from projectBundleURL: URL) -> ScalePriorBundle? {
        let url = projectBundleURL.appendingPathComponent("raw_capture/scale_priors.bin")
        guard let data = try? Data(contentsOf: url) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode(ScalePriorBundle.self, from: data)
    }

    /// Loads a full recorded session bundle (backward-compatible with v0.0.2 Schema v1 bundles).
    public static func loadSession(bundleURL: URL) -> RecordedSession {
        let framesDir = bundleURL.appendingPathComponent("raw_capture/frames", isDirectory: true)
        let depthsDir = bundleURL.appendingPathComponent("raw_capture/depths", isDirectory: true)
        let posesURL = bundleURL.appendingPathComponent("raw_capture/poses.jsonl")

        var keyframes: [KeyframeMeta] = []
        if let content = try? String(contentsOf: posesURL, encoding: .utf8) {
            let decoder = JSONDecoder()
            decoder.dateDecodingStrategy = .iso8601
            keyframes = content.components(separatedBy: .newlines).compactMap { line in
                guard !line.isEmpty, let data = line.data(using: .utf8) else { return nil }
                return try? decoder.decode(KeyframeMeta.self, from: data)
            }
        }
        let priors = readScalePriors(from: bundleURL) ?? ScalePriorBundle(schemaVersion: 1)
        return RecordedSession(
            bundleURL: bundleURL,
            framesDirectory: framesDir,
            depthsDirectory: depthsDir,
            keyframes: keyframes,
            scalePriors: priors
        )
    }

    /// Persists Phase 0 ablation / scale diagnostic CSV into `reconstruction/diagnostics/`.
    public static func writeDiagnosticCSV(_ csv: String, filename: String, to projectBundleURL: URL) {
        let diagDir = projectBundleURL.appendingPathComponent("reconstruction/diagnostics", isDirectory: true)
        try? FileManager.default.createDirectory(at: diagDir, withIntermediateDirectories: true)
        let url = diagDir.appendingPathComponent(filename)
        try? csv.write(to: url, atomically: true, encoding: .utf8)
    }
}

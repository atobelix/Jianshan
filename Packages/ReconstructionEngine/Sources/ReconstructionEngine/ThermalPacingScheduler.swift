import Foundation
import UIKit
import JianshanDomain

/// Persisted Stage 1 scale-lock checkpoint so reconstruction resumes without re-running ANE/LM (Review A1).
public struct Stage1CheckpointArtifact: Codable, Sendable {
    public let qualityRaw: String
    public let frameIndices: [Int]
    public let alphas: [Double]
    public let betas: [Double]
    public let confidenceTier: ScaleConfidenceTier
    public let verificationRMSMeters: Double
    public let savedAt: Date

    public init(
        qualityRaw: String,
        frameIndices: [Int],
        alphas: [Double],
        betas: [Double],
        confidenceTier: ScaleConfidenceTier,
        verificationRMSMeters: Double,
        savedAt: Date = Date()
    ) {
        self.qualityRaw = qualityRaw
        self.frameIndices = frameIndices
        self.alphas = alphas
        self.betas = betas
        self.confidenceTier = confidenceTier
        self.verificationRMSMeters = verificationRMSMeters
        self.savedAt = savedAt
    }
}

/// Persisted checkpoint manifest indicating the highest completed stage and artifact filename.
public struct ReconstructionCheckpoint: Codable, Sendable {
    public enum Stage: String, Codable, Sendable {
        case stage1ScaleLocked
        case stage3MeshExtracted
    }
    public let stage: Stage
    public let qualityRaw: String
    public let keyframeCount: Int
    public let stage1ArtifactFilename: String?
    public let stage3MeshFilename: String?
    public let updatedAt: Date
}

/// Closed-loop predictive thermal pacing, foreground lifecycle suspension (`willResignActive` /
/// `didBecomeActive`), and real stage artifact checkpointing (RFC v2.0 §5.3.3, Review A1/A2/R6/F).
public actor ThermalPacingScheduler {
    private var baselineStepMs: Double?
    private var recentStepMs: [Double] = []
    private var isSuspendedForBackground = false
    private var resumeContinuations: [CheckedContinuation<Void, Never>] = []
    private var resignObserver: NSObjectProtocol?
    private var activeObserver: NSObjectProtocol?

    public init() {}

    public func beginForegroundSession() async {
        baselineStepMs = nil
        recentStepMs.removeAll()
        isSuspendedForBackground = false

        let center = NotificationCenter.default
        let resignObs = center.addObserver(
            forName: UIApplication.willResignActiveNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            Task { await self?.handleWillResignActive() }
        }
        let activeObs = center.addObserver(
            forName: UIApplication.didBecomeActiveNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            Task { await self?.handleDidBecomeActive() }
        }
        self.resignObserver = resignObs
        self.activeObserver = activeObs

        await MainActor.run {
            UIApplication.shared.isIdleTimerDisabled = true
            UIDevice.current.isBatteryMonitoringEnabled = true
        }
    }

    public func endForegroundSession() async {
        if let resignObserver { NotificationCenter.default.removeObserver(resignObserver) }
        if let activeObserver { NotificationCenter.default.removeObserver(activeObserver) }
        resignObserver = nil
        activeObserver = nil
        isSuspendedForBackground = false
        let pending = resumeContinuations
        resumeContinuations.removeAll()
        for cont in pending { cont.resume() }

        await MainActor.run {
            UIApplication.shared.isIdleTimerDisabled = false
        }
    }

    private func handleWillResignActive() {
        isSuspendedForBackground = true
        JianshanLog.reconstruction.info("App resigning active: pausing GPU reconstruction after current step")
    }

    private func handleDidBecomeActive() {
        guard isSuspendedForBackground else { return }
        isSuspendedForBackground = false
        let pending = resumeContinuations
        resumeContinuations.removeAll()
        for cont in pending { cont.resume() }
        JianshanLog.reconstruction.info("App became active: resuming GPU reconstruction from checkpoint")
    }

    /// Suspends gracefully before submitting any new Metal/ANE work if the app moved to background (Review A2).
    public func waitUntilActiveIfSuspended() async {
        guard isSuspendedForBackground else { return }
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            if !self.isSuspendedForBackground {
                cont.resume()
            } else {
                self.resumeContinuations.append(cont)
            }
        }
    }

    /// Records step latency and returns cooldown sleep (ns), throttling status, and critical-thermal pause flag.
    public func paceAfterStep(durationSeconds: Double) async -> (sleepNanoseconds: UInt64, isThrottling: Bool, shouldPauseCritical: Bool) {
        let ms = max(1.0, durationSeconds * 1000.0)
        if baselineStepMs == nil {
            baselineStepMs = ms
        } else if recentStepMs.count < 3, let b = baselineStepMs {
            baselineStepMs = 0.5 * (b + ms)
        }
        recentStepMs.append(ms)
        if recentStepMs.count > 5 { recentStepMs.removeFirst() }

        let avgRecent = recentStepMs.reduce(0, +) / Double(max(1, recentStepMs.count))
        let ratio = avgRecent / max(baselineStepMs ?? ms, 1.0)

        let thermal = ProcessInfo.processInfo.thermalState
        let lowPower = ProcessInfo.processInfo.isLowPowerModeEnabled
        let batteryLevel = await MainActor.run { UIDevice.current.batteryLevel }

        if thermal == .critical {
            return (0, true, true)
        }

        var sleepMs: Double = 8.0
        var throttling = false
        if ratio > 1.35 {
            sleepMs = max(sleepMs, min(220.0, (ratio - 1.0) * 140.0))
            throttling = true
        }
        switch thermal {
        case .nominal: break
        case .fair: sleepMs = max(sleepMs, 45.0)
        case .serious: sleepMs = max(sleepMs, 220.0); throttling = true
        case .critical: return (0, true, true)
        @unknown default: sleepMs = max(sleepMs, 60.0)
        }
        if lowPower || (batteryLevel >= 0 && batteryLevel < 0.18) {
            sleepMs = max(sleepMs, 90.0)
            throttling = true
        }

        let ns = UInt64(sleepMs * 1_000_000.0)
        if ns > 0 { try? await Task.sleep(nanoseconds: ns) }
        return (ns, throttling, false)
    }

    // MARK: - Real Artifact Checkpointing (Write + Read, Review A1)

    public func saveStage1Artifact(
        _ artifact: Stage1CheckpointArtifact,
        keyframeCount: Int,
        in outDir: URL
    ) {
        let artName = "checkpoint_stage1.json"
        let artURL = outDir.appendingPathComponent(artName)
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        guard let artData = try? encoder.encode(artifact),
              (try? artData.write(to: artURL, options: .atomic)) != nil else { return }

        let manifest = ReconstructionCheckpoint(
            stage: .stage1ScaleLocked,
            qualityRaw: artifact.qualityRaw,
            keyframeCount: keyframeCount,
            stage1ArtifactFilename: artName,
            stage3MeshFilename: nil,
            updatedAt: Date()
        )
        if let mData = try? encoder.encode(manifest) {
            try? mData.write(to: outDir.appendingPathComponent("checkpoint.json"), options: .atomic)
        }
    }

    public func saveStage3Checkpoint(
        qualityRaw: String,
        keyframeCount: Int,
        meshFilename: String,
        in outDir: URL
    ) {
        let manifest = ReconstructionCheckpoint(
            stage: .stage3MeshExtracted,
            qualityRaw: qualityRaw,
            keyframeCount: keyframeCount,
            stage1ArtifactFilename: "checkpoint_stage1.json",
            stage3MeshFilename: meshFilename,
            updatedAt: Date()
        )
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        if let mData = try? encoder.encode(manifest) {
            try? mData.write(to: outDir.appendingPathComponent("checkpoint.json"), options: .atomic)
        }
    }

    public func loadCheckpoint(in outDir: URL, expectedQuality: String, expectedKeyframeCount: Int) -> ReconstructionCheckpoint? {
        let url = outDir.appendingPathComponent("checkpoint.json")
        guard let data = try? Data(contentsOf: url) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        guard let cp = try? decoder.decode(ReconstructionCheckpoint.self, from: data),
              cp.qualityRaw == expectedQuality,
              cp.keyframeCount == expectedKeyframeCount else {
            return nil
        }
        return cp
    }

    public func loadStage1Artifact(in outDir: URL, filename: String) -> Stage1CheckpointArtifact? {
        let url = outDir.appendingPathComponent(filename)
        guard let data = try? Data(contentsOf: url) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode(Stage1CheckpointArtifact.self, from: data)
    }

    public func clearCheckpoints(in outDir: URL) {
        for name in ["checkpoint.json", "checkpoint_stage1.json", "model_stage3_raw.ply"] {
            try? FileManager.default.removeItem(at: outDir.appendingPathComponent(name))
        }
    }
}

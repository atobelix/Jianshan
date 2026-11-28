import Foundation
import UIKit
import JianshanDomain

/// Closed-loop predictive thermal pacing & foreground checkpoint manager (RFC v2.0 §5.3.3, Review R6 & F).
/// - Never submits Metal GPU work from background tasks (strict iOS platform compliance).
/// - Keeps screen awake during foreground reconstruction and persists stage checkpoints for resume.
/// - Monitors per-step latency drift (`recentMs / baselineMs`), Low Power Mode, battery level, and thermalState.
public actor ThermalPacingScheduler {
    public struct Checkpoint: Codable, Sendable {
        public let stage: String
        public let completedStep: Int
        public let totalSteps: Int
        public let updatedAt: Date
    }

    private var baselineStepMs: Double?
    private var recentStepMs: [Double] = []

    public init() {}

    public func beginForegroundSession() async {
        baselineStepMs = nil
        recentStepMs.removeAll()
        await MainActor.run {
            UIApplication.shared.isIdleTimerDisabled = true
            UIDevice.current.isBatteryMonitoringEnabled = true
        }
    }

    public func endForegroundSession() async {
        await MainActor.run {
            UIApplication.shared.isIdleTimerDisabled = false
        }
    }

    /// Records the execution time of one compute step and returns the recommended cooldown sleep in nanoseconds.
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

        // Predictive throttling when latency drifts > 35% above baseline (early sign of silent SoC clock drop)
        if ratio > 1.35 {
            sleepMs = max(sleepMs, min(220.0, (ratio - 1.0) * 140.0))
            throttling = true
        }
        switch thermal {
        case .nominal:
            break
        case .fair:
            sleepMs = max(sleepMs, 45.0)
        case .serious:
            sleepMs = max(sleepMs, 220.0)
            throttling = true
        case .critical:
            return (0, true, true)
        @unknown default:
            sleepMs = max(sleepMs, 60.0)
        }
        if lowPower || (batteryLevel >= 0 && batteryLevel < 0.18) {
            sleepMs = max(sleepMs, 90.0)
            throttling = true
        }

        let ns = UInt64(sleepMs * 1_000_000.0)
        if ns > 0 {
            try? await Task.sleep(nanoseconds: ns)
        }
        return (ns, throttling, false)
    }

    public func saveCheckpoint(stage: String, completedStep: Int, totalSteps: Int, in outDir: URL) {
        let cp = Checkpoint(stage: stage, completedStep: completedStep, totalSteps: totalSteps, updatedAt: Date())
        let url = outDir.appendingPathComponent("checkpoint.json")
        if let data = try? JSONEncoder().encode(cp) {
            try? data.write(to: url, options: .atomic)
        }
    }

    public func clearCheckpoint(in outDir: URL) {
        let url = outDir.appendingPathComponent("checkpoint.json")
        try? FileManager.default.removeItem(at: url)
    }
}

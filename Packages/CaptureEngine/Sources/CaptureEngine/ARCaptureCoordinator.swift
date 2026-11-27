import Foundation
import ARKit
import AVFoundation
import CoreMotion
import UIKit
import JianshanDomain

public struct CaptureTelemetry: Sendable {
    public var capturedFrames: Int
    public var warning: CaptureQualityWarning?
    public var isFocusLocked: Bool
    public var estimatedOverlap: Double
    public var thermalState: ProcessInfo.ThermalState
    public var sparsePreviewPoints: [SIMD3<Float>]
    public var cameraTrajectory: [SIMD3<Float>]
}

/// Manages ARWorldTrackingConfiguration, camera intrinsic locking (focus/WB/exposure),
/// IMU motion monitoring, haptic feedback, and automatic/manual keyframe extraction.
public final class ARCaptureCoordinator: NSObject, ARSessionDelegate, @unchecked Sendable {
    public let session = ARSession()
    public var onTelemetryUpdate: (@Sendable (CaptureTelemetry) -> Void)?
    public var onProjectUpdated: (@Sendable (TerrainProject) -> Void)?

    private let filter = KeyframeFilter()
    private let motionManager = CMMotionManager()
    private let impactLight = UIImpactFeedbackGenerator(style: .light)
    private let impactWarning = UIImpactFeedbackGenerator(style: .medium)

    private var writer: DiskWriterActor?
    private var activeProject: TerrainProject?
    private var lastCapturedTransform: simd_float4x4?
    private var isRecording = false
    private var isAutoCapture = true
    private var previewMode: CapturePreviewMode = .qualityCheckOnly
    private var isFocusLocked = false
    private var lockedLensPosition: Float = 0.5
    private var latestAngularVelocity: Double = 0.0
    private var latestGravity = SIMD3<Float>(0, -1, 0)
    private var trajectory: [SIMD3<Float>] = []
    private var previewPoints: [SIMD3<Float>] = []
    private var isProcessingFrame = false

    public override init() {
        super.init()
        session.delegate = self
    }

    public func startSession(
        project: TerrainProject,
        projectStore: any ProjectStore,
        existingFrameCount: Int
    ) {
        self.activeProject = project
        self.writer = DiskWriterActor(projectStore: projectStore, startingIndex: existingFrameCount + 1)

        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.isAutoFocusEnabled = false
        config.environmentTexturing = .none
        session.run(config, options: [.resetTracking, .removeExistingAnchors])

        if motionManager.isDeviceMotionAvailable {
            motionManager.deviceMotionUpdateInterval = 1.0 / 30.0
            motionManager.startDeviceMotionUpdates(to: .init()) { [weak self] motion, _ in
                guard let self, let motion else { return }
                let r = motion.rotationRate
                self.latestAngularVelocity = sqrt(r.x * r.x + r.y * r.y + r.z * r.z)
                let g = motion.gravity
                self.latestGravity = SIMD3<Float>(Float(g.x), Float(g.y), Float(g.z))
            }
        }
    }

    public func stopSession() {
        isRecording = false
        session.pause()
        motionManager.stopDeviceMotionUpdates()
    }

    public func setRecording(_ enabled: Bool) {
        isRecording = enabled
    }

    public func setAutoCapture(_ enabled: Bool) {
        isAutoCapture = enabled
    }

    public func setPreviewMode(_ mode: CapturePreviewMode) {
        previewMode = mode
        if mode == .qualityCheckOnly {
            previewPoints.removeAll()
        }
    }

    /// Locks focus distance, exposure, and white balance to prevent camera intrinsics K drift ("bowl effect").
    public func lockCameraIntrinsics() -> Bool {
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            return false
        }
        do {
            try device.lockForConfiguration()
            if device.isFocusModeSupported(.locked) {
                device.setFocusModeLocked(lensPosition: device.lensPosition) { [weak self] _ in
                    self?.lockedLensPosition = device.lensPosition
                }
            }
            if device.isWhiteBalanceModeSupported(.locked) {
                device.whiteBalanceMode = .locked
            }
            if device.isExposureModeSupported(.locked) {
                device.exposureMode = .locked
            }
            device.unlockForConfiguration()
            isFocusLocked = true
            return true
        } catch {
            return false
        }
    }

    public func triggerManualShot() {
        guard let frame = session.currentFrame else { return }
        captureFrame(frame, force: true)
    }

    public func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard !isProcessingFrame else { return }

        if previewMode == .lightweightSparsePreview, let rawPoints = frame.rawFeaturePoints?.points {
            let sampled = filter.downsampleVoxelGrid(points: Array(rawPoints.prefix(600)))
            previewPoints = Array((previewPoints + sampled).suffix(2500))
        }

        if isRecording && isAutoCapture {
            captureFrame(frame, force: false)
        }
    }

    private func captureFrame(_ frame: ARFrame, force: Bool) {
        guard let project = activeProject, let writer else { return }
        isProcessingFrame = true

        let sharpness = KeyframeFilter.computeLaplacianVariance(pixelBuffer: frame.capturedImage)
        let lux = frame.lightEstimate.map { Double($0.ambientIntensity) }
        let eval = filter.evaluate(
            currentTransform: frame.camera.transform,
            lastTransform: lastCapturedTransform,
            sharpnessScore: sharpness,
            angularVelocityRadPerSec: latestAngularVelocity,
            ambientIntensityLux: lux
        )

        if let warning = eval.warning, !force {
            DispatchQueue.main.async { self.impactWarning.impactOccurred() }
            emitTelemetry(frameCount: project.frameCount, warning: warning, overlap: eval.estimatedOverlap)
            isProcessingFrame = false
            return
        }

        guard force || eval.shouldCapture else {
            emitTelemetry(frameCount: project.frameCount, warning: nil, overlap: eval.estimatedOverlap)
            isProcessingFrame = false
            return
        }

        let transform = frame.camera.transform
        lastCapturedTransform = transform
        trajectory.append(SIMD3<Float>(transform.columns.3.x, transform.columns.3.y, transform.columns.3.z))

        let transformArray = flatten4x4(transform)
        let intrinsicsArray = flatten3x3(frame.camera.intrinsics)
        let gravityArray = [latestGravity.x, latestGravity.y, latestGravity.z]
        let pixelBuffer = frame.capturedImage

        Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            defer { self.isProcessingFrame = false }
            do {
                let (updated, _) = try await writer.writeKeyframe(
                    pixelBuffer: pixelBuffer,
                    cameraTransform: transformArray,
                    intrinsics: intrinsicsArray,
                    gravityVector: gravityArray,
                    sharpnessScore: sharpness,
                    angularVelocity: self.latestAngularVelocity,
                    estimatedOverlap: eval.estimatedOverlap,
                    focusLensPosition: self.lockedLensPosition,
                    to: project
                )
                self.activeProject = updated
                await MainActor.run { self.impactLight.impactOccurred() }
                self.onProjectUpdated?(updated)
                self.emitTelemetry(frameCount: updated.frameCount, warning: eval.warning, overlap: eval.estimatedOverlap)
            } catch {
                self.emitTelemetry(frameCount: project.frameCount, warning: .motionBlur, overlap: eval.estimatedOverlap)
            }
        }
    }

    private func emitTelemetry(frameCount: Int, warning: CaptureQualityWarning?, overlap: Double) {
        let thermal = ProcessInfo.processInfo.thermalState
        let finalWarning = (thermal == .serious || thermal == .critical) ? .thermalHigh : warning
        onTelemetryUpdate?(CaptureTelemetry(
            capturedFrames: frameCount,
            warning: finalWarning,
            isFocusLocked: isFocusLocked,
            estimatedOverlap: overlap,
            thermalState: thermal,
            sparsePreviewPoints: previewPoints,
            cameraTrajectory: trajectory
        ))
    }

    private func flatten4x4(_ m: simd_float4x4) -> [Float] {
        [
            m.columns.0.x, m.columns.0.y, m.columns.0.z, m.columns.0.w,
            m.columns.1.x, m.columns.1.y, m.columns.1.z, m.columns.1.w,
            m.columns.2.x, m.columns.2.y, m.columns.2.z, m.columns.2.w,
            m.columns.3.x, m.columns.3.y, m.columns.3.z, m.columns.3.w
        ]
    }

    private func flatten3x3(_ m: simd_float3x3) -> [Float] {
        [
            m.columns.0.x, m.columns.0.y, m.columns.0.z,
            m.columns.1.x, m.columns.1.y, m.columns.1.z,
            m.columns.2.x, m.columns.2.y, m.columns.2.z
        ]
    }
}

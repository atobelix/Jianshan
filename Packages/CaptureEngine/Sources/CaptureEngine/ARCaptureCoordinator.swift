import Foundation
import ARKit
import RealityKit
import AVFoundation
import CoreMotion
import UIKit
import JianshanDomain
import GeodesyEngine

public struct CaptureTelemetry: Sendable {
    public var capturedFrames: Int
    public var warning: CaptureQualityWarning?
    public var isFocusLocked: Bool
    public var estimatedOverlap: Double
    public var thermalState: ProcessInfo.ThermalState
    public var detectedTagIDs: [Int]
    public var verifiedPointCount: Int
    public var coverageAreaSqMeters: Double
}

/// Manages ARWorldTrackingConfiguration, automatic camera intrinsic locking on capture start,
/// multi-view cross-validated RGB feature point tracking (without cluttering camera frustum cones),
/// AprilTag 36h11 detection, and incremental disk persistence.
public final class ARCaptureCoordinator: NSObject, ARSessionDelegate, @unchecked Sendable {
    public let session = ARSession()
    public var onTelemetryUpdate: (@Sendable (CaptureTelemetry) -> Void)?
    public var onProjectUpdated: (@Sendable (TerrainProject) -> Void)?

    private weak var attachedARView: ARView?
    private let filter = KeyframeFilter()
    private let pointTracker = FeaturePointTracker(minObservations: 3, maxStdDevMeters: 0.06)
    private let tagDetector: any FiducialTargetDetector = VisionAprilTagDetector()
    private let motionManager = CMMotionManager()
    private let impactCapture = UIImpactFeedbackGenerator(style: .light)
    private let impactWarning = UIImpactFeedbackGenerator(style: .medium)
    private let impactTagDetected = UIImpactFeedbackGenerator(style: .heavy)

    private var writer: DiskWriterActor?
    private var projectStore: (any ProjectStore)?
    private var activeProject: TerrainProject?
    private var lastCapturedTransform: simd_float4x4?
    private var isRecording = false
    private var isAutoCapture = true
    private var isFocusLocked = false
    private var lockedLensPosition: Float = 0.5
    private var latestAngularVelocity: Double = 0.0
    private var latestGravity = SIMD3<Float>(0, -1, 0)
    private var detectedTagIDs: Set<Int> = []
    private var frameCounter: Int = 0
    private var isProcessingFrame = false
    private var isDetectingTags = false

    public override init() {
        super.init()
        session.delegate = self
    }

    @MainActor
    public func attachARView(_ view: ARView) {
        self.attachedARView = view
        view.session = session
        // Clean full-screen camera view without intrusive spatial frustum cones
        view.debugOptions = []
    }

    public func startSession(
        project: TerrainProject,
        projectStore: any ProjectStore,
        existingFrameCount: Int
    ) {
        self.activeProject = project
        self.projectStore = projectStore
        self.writer = DiskWriterActor(projectStore: projectStore, startingIndex: existingFrameCount + 1)
        self.pointTracker.reset()
        self.lastCapturedTransform = nil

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

    public func stopSessionAndFlush() async -> TerrainProject? {
        isRecording = false
        session.pause()
        motionManager.stopDeviceMotionUpdates()

        guard let project = activeProject, let writer else { return activeProject }
        let verified = pointTracker.verifiedPoints()
        if !verified.isEmpty,
           let updated = try? await writer.writeVerifiedRGBCloud(verified, to: project) {
            self.activeProject = updated
            self.onProjectUpdated?(updated)
            return updated
        }
        return activeProject
    }

    public func setRecording(_ enabled: Bool) {
        isRecording = enabled
        // Automatically lock camera intrinsics (focus, exposure, WB) when capture begins
        if enabled && !isFocusLocked {
            _ = lockCameraIntrinsics()
        }
    }

    public func setAutoCapture(_ enabled: Bool) {
        isAutoCapture = enabled
    }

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
        frameCounter += 1

        // Cross-validate ARKit feature points across frames using persistent identifiers & sample real RGB
        if frameCounter % 3 == 0, let raw = frame.rawFeaturePoints {
            pointTracker.ingest(
                points: raw.points,
                identifiers: raw.identifiers,
                cameraTransform: frame.camera.transform,
                intrinsics: frame.camera.intrinsics,
                pixelBuffer: frame.capturedImage
            )
            if frameCounter % 15 == 0, let project = activeProject {
                emitTelemetry(frameCount: project.frameCount, warning: nil, overlap: 1.0)
            }
        }

        if frameCounter % 15 == 0, !isDetectingTags {
            detectAprilTags(in: frame)
        }

        if isRecording && isAutoCapture && !isProcessingFrame {
            captureFrame(frame, force: false)
        }
    }

    private func detectAprilTags(in frame: ARFrame) {
        guard let project = activeProject, let store = projectStore else { return }
        isDetectingTags = true
        let buffer = frame.capturedImage
        let cameraTransform = frame.camera.transform

        Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            defer { self.isDetectingTags = false }
            let tags = await self.tagDetector.detectTargets(in: buffer)
            guard !tags.isEmpty else { return }

            var newlyAdded: [ControlPoint] = []
            for tag in tags where !self.detectedTagIDs.contains(tag.id) {
                self.detectedTagIDs.insert(tag.id)
                let camPos = SIMD3<Float>(cameraTransform.columns.3.x, cameraTransform.columns.3.y, cameraTransform.columns.3.z)
                let forward = -SIMD3<Float>(cameraTransform.columns.2.x, cameraTransform.columns.2.y, cameraTransform.columns.2.z)
                let estPos = camPos + simd_normalize(forward) * 1.5
                newlyAdded.append(ControlPoint(
                    label: "Tag-\(tag.id)",
                    tagID: tag.id,
                    localPosition: [Double(estPos.x), Double(estPos.y), Double(estPos.z)],
                    source: .aprilTag
                ))
            }

            if !newlyAdded.isEmpty {
                await MainActor.run { self.impactTagDetected.impactOccurred() }
                if var record = try? await store.loadCalibration(for: project) {
                    record.controlPoints.append(contentsOf: newlyAdded)
                    record.updatedAt = Date()
                    try? await store.saveCalibration(record, for: project)
                }
            }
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
            isProcessingFrame = false
            return
        }

        let transform = frame.camera.transform
        lastCapturedTransform = transform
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
                await MainActor.run { self.impactCapture.impactOccurred() }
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
        let verifiedCount = pointTracker.verifiedPoints().count
        let area = pointTracker.estimatedCoverageAreaSqMeters()
        onTelemetryUpdate?(CaptureTelemetry(
            capturedFrames: frameCount,
            warning: finalWarning,
            isFocusLocked: isFocusLocked,
            estimatedOverlap: overlap,
            thermalState: thermal,
            detectedTagIDs: Array(detectedTagIDs).sorted(),
            verifiedPointCount: verifiedCount,
            coverageAreaSqMeters: area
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

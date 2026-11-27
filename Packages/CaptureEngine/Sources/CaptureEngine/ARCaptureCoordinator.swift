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
    public var sparsePointCount: Int
}

/// Manages ARWorldTrackingConfiguration, camera intrinsic locking, IMU motion monitoring,
/// live 3D camera frustum cones (green/yellow by overlap), sparse feature point preview,
/// AprilTag 36h11 detection with haptics, and incremental disk persistence.
public final class ARCaptureCoordinator: NSObject, ARSessionDelegate, @unchecked Sendable {
    public let session = ARSession()
    public var onTelemetryUpdate: (@Sendable (CaptureTelemetry) -> Void)?
    public var onProjectUpdated: (@Sendable (TerrainProject) -> Void)?

    private weak var attachedARView: ARView?
    private let overlayAnchor = AnchorEntity(world: .zero)
    private let frustumContainer = Entity()
    private let sparseCloudContainer = Entity()

    private let filter = KeyframeFilter()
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
    private var previewMode: CapturePreviewMode = .qualityCheckOnly
    private var isFocusLocked = false
    private var lockedLensPosition: Float = 0.5
    private var latestAngularVelocity: Double = 0.0
    private var latestGravity = SIMD3<Float>(0, -1, 0)
    private var accumulatedSparsePoints: [SIMD3<Float>] = []
    private var detectedTagIDs: Set<Int> = []
    private var frameCounter: Int = 0
    private var isProcessingFrame = false
    private var isDetectingTags = false

    public override init() {
        super.init()
        session.delegate = self
        overlayAnchor.addChild(frustumContainer)
        overlayAnchor.addChild(sparseCloudContainer)
    }

    @MainActor
    public func attachARView(_ view: ARView) {
        self.attachedARView = view
        view.session = session
        if overlayAnchor.scene == nil {
            view.scene.addAnchor(overlayAnchor)
        }
    }

    public func startSession(
        project: TerrainProject,
        projectStore: any ProjectStore,
        existingFrameCount: Int
    ) {
        self.activeProject = project
        self.projectStore = projectStore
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

    public func stopSessionAndFlush() async -> TerrainProject? {
        isRecording = false
        session.pause()
        motionManager.stopDeviceMotionUpdates()

        guard let project = activeProject, let writer, !accumulatedSparsePoints.isEmpty else {
            return activeProject
        }
        let downsampled = filter.downsampleVoxelGrid(points: accumulatedSparsePoints)
        if let updated = try? await writer.writePreviewPointCloud(downsampled, to: project) {
            self.activeProject = updated
            self.onProjectUpdated?(updated)
            return updated
        }
        return activeProject
    }

    public func setRecording(_ enabled: Bool) {
        isRecording = enabled
    }

    public func setAutoCapture(_ enabled: Bool) {
        isAutoCapture = enabled
    }

    public func setPreviewMode(_ mode: CapturePreviewMode) {
        previewMode = mode
        Task { @MainActor [weak self] in
            guard let self else { return }
            self.sparseCloudContainer.isEnabled = (mode == .lightweightSparsePreview)
            if mode == .qualityCheckOnly {
                self.sparseCloudContainer.children.removeAll()
            }
        }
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

        // Always accumulate voxel-downsampled sparse feature points for preview_cloud.ply
        if frameCounter % 5 == 0, let rawPoints = frame.rawFeaturePoints?.points, !rawPoints.isEmpty {
            let chunk = Array(rawPoints.prefix(400))
            accumulatedSparsePoints.append(contentsOf: chunk)
            if accumulatedSparsePoints.count > 12_000 {
                accumulatedSparsePoints = filter.downsampleVoxelGrid(points: accumulatedSparsePoints)
            }
            if previewMode == .lightweightSparsePreview {
                let sampled = filter.downsampleVoxelGrid(points: chunk)
                Task { @MainActor [weak self] in
                    self?.renderSparsePreviewBatch(sampled)
                }
            }
        }

        // Throttled AprilTag 36h11 detection every 12th frame
        if frameCounter % 12 == 0, !isDetectingTags {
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
                // Estimate 3D world position 1.5m along camera forward ray as initial local anchor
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
            emitTelemetry(frameCount: project.frameCount, warning: nil, overlap: eval.estimatedOverlap)
            isProcessingFrame = false
            return
        }

        let transform = frame.camera.transform
        lastCapturedTransform = transform
        let isOverlapHealthy = eval.estimatedOverlap >= 0.60
        Task { @MainActor [weak self] in
            self?.addCameraFrustumCone(at: transform, healthyOverlap: isOverlapHealthy)
        }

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

    @MainActor
    private func addCameraFrustumCone(at transform: simd_float4x4, healthyOverlap: Bool) {
        let color: UIColor = healthyOverlap
            ? UIColor(red: 0.18, green: 0.85, blue: 0.55, alpha: 0.72)
            : UIColor(red: 0.96, green: 0.78, blue: 0.18, alpha: 0.80)
        let mesh = Self.makeCameraFrustumMesh()
        let mat = UnlitMaterial(color: color)
        let cone = ModelEntity(mesh: mesh, materials: [mat])
        cone.transform = Transform(matrix: transform)
        frustumContainer.addChild(cone)
    }

    @MainActor
    private static func makeCameraFrustumMesh() -> MeshResource {
        // 4-sided camera frustum pyramid (apex at camera center, opening along -Z) compatible with iOS 17+
        let w: Float = 0.042
        let h: Float = 0.028
        let d: Float = -0.075
        let positions: [SIMD3<Float>] = [
            SIMD3<Float>(0, 0, 0),
            SIMD3<Float>(-w,  h, d),
            SIMD3<Float>( w,  h, d),
            SIMD3<Float>( w, -h, d),
            SIMD3<Float>(-w, -h, d)
        ]
        let indices: [UInt32] = [
            0, 1, 2,
            0, 2, 3,
            0, 3, 4,
            0, 4, 1,
            1, 4, 3,
            1, 3, 2
        ]
        var desc = MeshDescriptor(name: "CameraFrustum")
        desc.positions = MeshBuffers.Positions(positions)
        desc.primitives = .triangles(indices)
        return (try? MeshResource.generate(from: [desc])) ?? MeshResource.generateBox(size: 0.04)
    }

    @MainActor
    private func renderSparsePreviewBatch(_ points: [SIMD3<Float>]) {
        guard sparseCloudContainer.children.count < 600 else { return }
        let dotMesh = MeshResource.generateSphere(radius: 0.008)
        let mat = UnlitMaterial(color: UIColor(red: 0.25, green: 0.88, blue: 0.82, alpha: 0.65))
        for p in points.prefix(30) {
            let dot = ModelEntity(mesh: dotMesh, materials: [mat])
            dot.position = p
            sparseCloudContainer.addChild(dot)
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
            detectedTagIDs: Array(detectedTagIDs).sorted(),
            sparsePointCount: accumulatedSparsePoints.count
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

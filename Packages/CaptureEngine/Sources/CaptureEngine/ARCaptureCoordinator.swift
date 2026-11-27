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

/// Manages ARWorldTrackingConfiguration with adaptive auto-focus (per-frame intrinsics recorded),
/// dwell-based refinement capture, live visual coverage feedback (translucent blue unscanned guide
/// + triangulated scanned patches + subtle semi-transparent camera pose cones), and multi-view
/// cross-validated RGB point tracking.
public final class ARCaptureCoordinator: NSObject, ARSessionDelegate, @unchecked Sendable {
    public let session = ARSession()
    public var onTelemetryUpdate: (@Sendable (CaptureTelemetry) -> Void)?
    public var onProjectUpdated: (@Sendable (TerrainProject) -> Void)?

    private weak var attachedARView: ARView?
    private let overlayAnchor = AnchorEntity(world: .zero)
    private let scannedPatchContainer = Entity()
    private let frustumContainer = Entity()
    private let unscannedGuideAnchor = AnchorEntity(.camera)
    private var unscannedGuideEntity: ModelEntity?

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
    private var lastCaptureTime: Date = .distantPast
    private var isRecording = false
    private var isAutoCapture = true
    private var latestAngularVelocity: Double = 0.0
    private var latestGravity = SIMD3<Float>(0, -1, 0)
    private var detectedTagIDs: Set<Int> = []
    private var renderedPatchCells: Set<SIMD3<Int32>> = []
    private var frameCounter: Int = 0
    private var isProcessingFrame = false
    private var isDetectingTags = false

    public override init() {
        super.init()
        session.delegate = self
        overlayAnchor.addChild(scannedPatchContainer)
        overlayAnchor.addChild(frustumContainer)
    }

    @MainActor
    public func attachARView(_ view: ARView) {
        self.attachedARView = view
        view.session = session
        view.debugOptions = []
        if overlayAnchor.scene == nil {
            view.scene.addAnchor(overlayAnchor)
        }
        setupUnscannedBlueGuide(in: view)
    }

    @MainActor
    private func setupUnscannedBlueGuide(in view: ARView) {
        guard unscannedGuideEntity == nil else { return }
        // Subtle high-transparency blue scan guide indicating active unscanned viewport area
        let plane = MeshResource.generatePlane(width: 0.72, height: 0.52, cornerRadius: 0.06)
        var mat = UnlitMaterial(color: UIColor(red: 0.20, green: 0.56, blue: 0.96, alpha: 0.12))
        mat.blending = .transparent(opacity: 0.14)
        let guide = ModelEntity(mesh: plane, materials: [mat])
        guide.position = SIMD3<Float>(0, 0, -1.35)
        guide.isEnabled = false
        unscannedGuideAnchor.addChild(guide)
        view.scene.addAnchor(unscannedGuideAnchor)
        self.unscannedGuideEntity = guide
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
        self.lastCaptureTime = .distantPast
        self.renderedPatchCells.removeAll()

        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        // Allow adaptive auto-focus so near objects (desk/chair) and far walls both stay sharp;
        // ARKit updates frame.camera.intrinsics per frame automatically.
        config.isAutoFocusEnabled = true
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
        Task { @MainActor [weak self] in
            self?.unscannedGuideEntity?.isEnabled = enabled
        }
    }

    public func setAutoCapture(_ enabled: Bool) {
        isAutoCapture = enabled
    }

    public func triggerManualShot() {
        guard let frame = session.currentFrame else { return }
        captureFrame(frame, force: true)
    }

    public func session(_ session: ARSession, didUpdate frame: ARFrame) {
        frameCounter += 1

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
                if isRecording {
                    let verified = pointTracker.verifiedPoints()
                    Task { @MainActor [weak self] in
                        self?.updateScannedMeshPatches(from: verified)
                    }
                }
            }
        }

        if frameCounter % 18 == 0, !isDetectingTags {
            detectAprilTags(in: frame)
        }

        if isRecording && isAutoCapture && !isProcessingFrame {
            captureFrame(frame, force: false)
        }
    }

    /// Renders lightweight translucent triangular approximation patches over areas with verified 3D points
    /// so the user immediately sees which parts of the scene are covered vs blank.
    @MainActor
    private func updateScannedMeshPatches(from points: [VerifiedColoredPoint]) {
        guard renderedPatchCells.count < 320 else { return }
        let cellSize: Float = 0.22
        var cellBuckets: [SIMD3<Int32>: [VerifiedColoredPoint]] = [:]

        for pt in points {
            let key = SIMD3<Int32>(
                Int32(floor(pt.position.x / cellSize)),
                Int32(floor(pt.position.y / cellSize)),
                Int32(floor(pt.position.z / cellSize))
            )
            if !renderedPatchCells.contains(key) {
                cellBuckets[key, default: []].append(pt)
            }
        }

        var added = 0
        for (key, pts) in cellBuckets where pts.count >= 3 && added < 12 {
            renderedPatchCells.insert(key)
            added += 1

            let p0 = pts[0].position
            let p1 = pts[pts.count / 2].position
            let p2 = pts[pts.count - 1].position
            guard simd_distance(p0, p1) > 0.02, simd_distance(p1, p2) > 0.02 else { continue }

            var desc = MeshDescriptor(name: "ScanPatch")
            desc.positions = MeshBuffers.Positions([p0, p1, p2])
            desc.primitives = .triangles([0, 1, 2])
            if let mesh = try? MeshResource.generate(from: [desc]) {
                let c = pts[0].color
                var mat = UnlitMaterial(color: UIColor(
                    red: CGFloat(c.x) / 255.0,
                    green: CGFloat(c.y) / 255.0,
                    blue: CGFloat(c.z) / 255.0,
                    alpha: 0.42
                ))
                mat.blending = .transparent(opacity: 0.42)
                mat.faceCulling = .none
                let entity = ModelEntity(mesh: mesh, materials: [mat])
                scannedPatchContainer.addChild(entity)
            }
        }
    }

    @MainActor
    private func addSubtleCameraFrustum(at transform: simd_float4x4) {
        guard frustumContainer.children.count < 120 else { return }
        let w: Float = 0.022
        let h: Float = 0.015
        let d: Float = -0.042
        let positions: [SIMD3<Float>] = [
            SIMD3<Float>(0, 0, 0),
            SIMD3<Float>(-w,  h, d),
            SIMD3<Float>( w,  h, d),
            SIMD3<Float>( w, -h, d),
            SIMD3<Float>(-w, -h, d)
        ]
        let indices: [UInt32] = [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1]
        var desc = MeshDescriptor(name: "SubtleFrustum")
        desc.positions = MeshBuffers.Positions(positions)
        desc.primitives = .triangles(indices)
        guard let mesh = try? MeshResource.generate(from: [desc]) else { return }
        var mat = UnlitMaterial(color: UIColor(red: 0.25, green: 0.85, blue: 0.78, alpha: 0.26))
        mat.blending = .transparent(opacity: 0.26)
        mat.faceCulling = .none
        let cone = ModelEntity(mesh: mesh, materials: [mat])
        cone.transform = Transform(matrix: transform)
        frustumContainer.addChild(cone)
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
        let elapsed = Date().timeIntervalSince(lastCaptureTime)
        let eval = filter.evaluate(
            currentTransform: frame.camera.transform,
            lastTransform: lastCapturedTransform,
            secondsSinceLastCapture: elapsed,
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
        lastCaptureTime = Date()
        Task { @MainActor [weak self] in
            self?.addSubtleCameraFrustum(at: transform)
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
                    focusLensPosition: 0.5,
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
        let stats = pointTracker.fastStats()
        onTelemetryUpdate?(CaptureTelemetry(
            capturedFrames: frameCount,
            warning: finalWarning,
            isFocusLocked: false,
            estimatedOverlap: overlap,
            thermalState: thermal,
            detectedTagIDs: Array(detectedTagIDs).sorted(),
            verifiedPointCount: stats.verifiedCount,
            coverageAreaSqMeters: stats.coverageAreaSqMeters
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

import Foundation
import ARKit
import RealityKit
import CoreMotion
import AVFoundation
import UIKit
import simd
import JianshanDomain
import GeodesyEngine

public struct CaptureTelemetry: Sendable {
    public var capturedFrames: Int
    public var warning: CaptureQualityWarning?
    public var estimatedOverlap: Double
    public var thermalState: ProcessInfo.ThermalState
    public var detectedTagIDs: [Int]
    public var verifiedPointCount: Int
    public var coverageAreaSqMeters: Double

    public init(
        capturedFrames: Int = 0,
        warning: CaptureQualityWarning? = nil,
        estimatedOverlap: Double = 1.0,
        thermalState: ProcessInfo.ThermalState = .nominal,
        detectedTagIDs: [Int] = [],
        verifiedPointCount: Int = 0,
        coverageAreaSqMeters: Double = 0.0
    ) {
        self.capturedFrames = capturedFrames
        self.warning = warning
        self.estimatedOverlap = estimatedOverlap
        self.thermalState = thermalState
        self.detectedTagIDs = detectedTagIDs
        self.verifiedPointCount = verifiedPointCount
        self.coverageAreaSqMeters = coverageAreaSqMeters
    }
}

/// Manages ARWorldTrackingConfiguration with adaptive auto-focus (per-frame intrinsics recorded),
/// dwell-based refinement capture, batched live visual coverage feedback (translucent blue unscanned
/// guide + single-draw-call triangulated scanned mesh + shared-mesh camera pose cones), and
/// thread-safe multi-view cross-validated RGB point tracking.
///
/// Threading contract:
/// - All mutable session/telemetry state is synchronized by `stateLock` (`NSLock`).
/// - All RealityKit scene graph mutations run exclusively on `@MainActor`.
/// - `CVPixelBuffer` frames are compressed to `Data` before async disk writes so ARKit's buffer pool is never starved.
public final class ARCaptureCoordinator: NSObject, ARSessionDelegate, @unchecked Sendable {
    public let session = ARSession()
    public var onTelemetryUpdate: (@Sendable (CaptureTelemetry) -> Void)?
    public var onProjectUpdated: (@Sendable (TerrainProject) -> Void)?

    private weak var attachedARView: ARView?
    private let overlayAnchor = AnchorEntity(world: .zero)
    private let frustumContainer = Entity()
    private let unscannedGuideAnchor = AnchorEntity(.camera)
    private var unscannedGuideEntity: ModelEntity?
    private var scannedMeshEntity: ModelEntity?
    private var sharedFrustumMesh: MeshResource?
    private var sharedFrustumMaterial: UnlitMaterial?

    private let filter = KeyframeFilter()
    private let pointTracker = FeaturePointTracker(minObservations: 3, maxStdDevMeters: 0.06)
    private let tagDetector: any FiducialTargetDetector = VisionAprilTagDetector()
    private let motionManager = CMMotionManager()
    private let impactCapture = UIImpactFeedbackGenerator(style: .light)
    private let impactWarning = UIImpactFeedbackGenerator(style: .medium)
    private let impactTagDetected = UIImpactFeedbackGenerator(style: .heavy)

    private let stateLock = NSLock()
    private var writer: DiskWriterActor?
    private var projectStore: (any ProjectStore)?
    private var activeProject: TerrainProject?
    private var lastCapturedTransform: simd_float4x4?
    private var lastCaptureTime: Date = .distantPast
    private var isRecording = false
    private var isAutoCapture = true
    private var pendingManualShot = false
    private var latestAngularVelocity: Double = 0.0
    private var latestGravity = SIMD3<Float>(0, -1, 0)
    private var latestOverlap: Double = 1.0
    private var detectedTagIDs: Set<Int> = []
    private var frameCounter: Int = 0
    private var isProcessingFrame = false
    private var isDetectingTags = false

    public override init() {
        super.init()
        session.delegate = self
        overlayAnchor.addChild(frustumContainer)
    }

    private func withState<T>(_ body: () -> T) -> T {
        stateLock.lock()
        defer { stateLock.unlock() }
        return body()
    }

    @MainActor
    public func attachARView(_ arView: ARView) {
        self.attachedARView = arView
        arView.session = session
        arView.automaticallyConfigureSession = false
        arView.scene.addAnchor(overlayAnchor)
        arView.scene.addAnchor(unscannedGuideAnchor)
        setupUnscannedBlueGuide()
        setupSharedVisualResources()
    }

    @MainActor
    private func setupUnscannedBlueGuide() {
        unscannedGuideAnchor.children.removeAll()
        let plane = MeshResource.generatePlane(width: 1.5, depth: 1.5)
        var mat = UnlitMaterial(color: UIColor(red: 0.12, green: 0.56, blue: 0.96, alpha: 0.14))
        mat.blending = .transparent(opacity: 0.14)
        let entity = ModelEntity(mesh: plane, materials: [mat])
        entity.position = SIMD3<Float>(0, 0, -1.2)
        entity.orientation = simd_quatf(angle: .pi / 2, axis: SIMD3<Float>(1, 0, 0))
        entity.isEnabled = false
        unscannedGuideAnchor.addChild(entity)
        unscannedGuideEntity = entity
    }

    @MainActor
    private func setupSharedVisualResources() {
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
        let indices: [UInt32] = [
            0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1,
            0, 2, 1, 0, 3, 2, 0, 4, 3, 0, 1, 4
        ]
        var desc = MeshDescriptor(name: "SharedSubtleFrustum")
        desc.positions = MeshBuffers.Positions(positions)
        desc.primitives = .triangles(indices)
        sharedFrustumMesh = try? MeshResource.generate(from: [desc])
        var mat = UnlitMaterial(color: UIColor(red: 0.25, green: 0.85, blue: 0.78, alpha: 0.26))
        mat.blending = .transparent(opacity: 0.26)
        sharedFrustumMaterial = mat
    }

    public func startSession(
        project: TerrainProject,
        projectStore: any ProjectStore,
        existingFrameCount: Int = 0
    ) {
        let newWriter = DiskWriterActor(projectStore: projectStore, startingIndex: max(project.frameCount, existingFrameCount) + 1)
        withState {
            self.activeProject = project
            self.projectStore = projectStore
            self.writer = newWriter
            self.lastCapturedTransform = nil
            self.lastCaptureTime = .distantPast
            self.isRecording = false
            self.pendingManualShot = false
            self.latestOverlap = 1.0
            self.detectedTagIDs.removeAll()
            self.frameCounter = 0
            self.isProcessingFrame = false
            self.isDetectingTags = false
        }
        pointTracker.reset()

        Task { @MainActor [weak self] in
            self?.scannedMeshEntity?.removeFromParent()
            self?.scannedMeshEntity = nil
            self?.frustumContainer.children.removeAll()
            self?.unscannedGuideEntity?.isEnabled = false
        }

        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.planeDetection = [.horizontal, .vertical]
        config.isAutoFocusEnabled = true
        config.environmentTexturing = .none
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        JianshanLog.capture.info("AR capture session started for project \(project.id.uuidString, privacy: .public)")

        if motionManager.isDeviceMotionAvailable {
            motionManager.deviceMotionUpdateInterval = 1.0 / 30.0
            motionManager.startDeviceMotionUpdates(to: .init()) { [weak self] motion, _ in
                guard let self, let motion else { return }
                let r = motion.rotationRate
                let angVel = sqrt(r.x * r.x + r.y * r.y + r.z * r.z)
                let g = motion.gravity
                let grav = SIMD3<Float>(Float(g.x), Float(g.y), Float(g.z))
                self.withState {
                    self.latestAngularVelocity = angVel
                    self.latestGravity = grav
                }
            }
        }
    }

    public func stopSessionAndFlush() async -> TerrainProject? {
        let snapshot = withState { () -> (TerrainProject?, DiskWriterActor?) in
            self.isRecording = false
            self.pendingManualShot = false
            return (self.activeProject, self.writer)
        }
        session.pause()
        motionManager.stopDeviceMotionUpdates()

        guard let project = snapshot.0, let writer = snapshot.1 else { return snapshot.0 }
        let verified = pointTracker.verifiedPoints()
        guard !verified.isEmpty else { return project }
        do {
            let updated = try await writer.writeVerifiedRGBCloud(verified, to: project)
            withState { self.activeProject = updated }
            onProjectUpdated?(updated)
            JianshanLog.capture.info("Flushed \(verified.count) verified RGB points on stop")
            return updated
        } catch {
            JianshanLog.capture.error("Failed to flush verified RGB cloud: \(error.localizedDescription, privacy: .public)")
            return project
        }
    }

    public func setRecording(_ enabled: Bool) {
        withState { self.isRecording = enabled }
        Task { @MainActor [weak self] in
            self?.unscannedGuideEntity?.isEnabled = enabled
        }
    }

    public func setAutoCapture(_ enabled: Bool) {
        withState { self.isAutoCapture = enabled }
    }

    /// Requests a manual keyframe shot to be executed safely on ARKit's delegate queue on the next frame.
    public func triggerManualShot() {
        withState { self.pendingManualShot = true }
    }

    public func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let tick = withState { () -> (count: Int, recording: Bool, auto: Bool, manual: Bool, busy: Bool, detecting: Bool, project: TerrainProject?, overlap: Double) in
            self.frameCounter += 1
            let manual = self.pendingManualShot
            if manual { self.pendingManualShot = false }
            return (
                self.frameCounter,
                self.isRecording,
                self.isAutoCapture,
                manual,
                self.isProcessingFrame,
                self.isDetectingTags,
                self.activeProject,
                self.latestOverlap
            )
        }

        if tick.count % 3 == 0, let raw = frame.rawFeaturePoints {
            pointTracker.ingest(
                points: raw.points,
                identifiers: raw.identifiers,
                cameraTransform: frame.camera.transform,
                intrinsics: frame.camera.intrinsics,
                pixelBuffer: frame.capturedImage
            )
            if tick.count % 15 == 0, let project = tick.project {
                emitTelemetry(frameCount: project.frameCount, warning: nil, overlap: tick.overlap)
                if tick.recording {
                    let sampled = pointTracker.verifiedPoints(maxCount: 900)
                    Task { @MainActor [weak self] in
                        self?.updateBatchedScannedMesh(from: sampled)
                    }
                }
            }
        }

        if tick.count % 18 == 0, !tick.detecting {
            detectAprilTags(in: frame)
        }

        if tick.manual && !tick.busy {
            captureFrame(frame, force: true)
        } else if tick.recording && tick.auto && !tick.busy {
            captureFrame(frame, force: false)
        }
    }

    /// Renders all scanned triangular coverage patches as a SINGLE batched `ModelEntity` (1 draw call,
    /// bounded triangle count) to eliminate per-patch entity & MeshResource accumulation.
    @MainActor
    private func updateBatchedScannedMesh(from verified: [VerifiedColoredPoint]) {
        guard verified.count >= 3 else { return }
        let cellSize: Float = 0.24
        var cellPoints: [SIMD3<Int32>: [VerifiedColoredPoint]] = [:]
        cellPoints.reserveCapacity(min(verified.count, 320))

        for pt in verified {
            let key = SIMD3<Int32>(
                Int32(floor(pt.position.x / cellSize)),
                Int32(floor(pt.position.y / cellSize)),
                Int32(floor(pt.position.z / cellSize))
            )
            if (cellPoints[key]?.count ?? 0) < 3 {
                cellPoints[key, default: []].append(pt)
            }
        }

        var positions: [SIMD3<Float>] = []
        var indices: [UInt32] = []
        let maxTriangles = 400
        positions.reserveCapacity(min(cellPoints.count, maxTriangles) * 3)
        indices.reserveCapacity(min(cellPoints.count, maxTriangles) * 6)

        var triCount = 0
        for pts in cellPoints.values where pts.count >= 3 {
            guard triCount < maxTriangles else { break }
            let p0 = pts[0].position
            let p1 = pts[1].position
            let p2 = pts[2].position
            guard simd_distance(p0, p1) > 0.02, simd_distance(p1, p2) > 0.02 else { continue }

            let base = UInt32(positions.count)
            positions.append(contentsOf: [p0, p1, p2])
            // Double-sided winding for iOS 17+ compatibility without UnlitMaterial.faceCulling
            indices.append(contentsOf: [base, base + 1, base + 2, base, base + 2, base + 1])
            triCount += 1
        }

        guard !positions.isEmpty else { return }
        var desc = MeshDescriptor(name: "BatchedScanCoverage")
        desc.positions = MeshBuffers.Positions(positions)
        desc.primitives = .triangles(indices)
        guard let mesh = try? MeshResource.generate(from: [desc]) else { return }

        if let existing = scannedMeshEntity {
            existing.model?.mesh = mesh
        } else {
            var mat = UnlitMaterial(color: UIColor(red: 0.18, green: 0.84, blue: 0.76, alpha: 0.34))
            mat.blending = .transparent(opacity: 0.34)
            let entity = ModelEntity(mesh: mesh, materials: [mat])
            overlayAnchor.addChild(entity)
            scannedMeshEntity = entity
        }
    }

    @MainActor
    private func addSubtleCameraFrustum(at transform: simd_float4x4) {
        guard let mesh = sharedFrustumMesh, let mat = sharedFrustumMaterial else { return }
        if frustumContainer.children.count >= 60 {
            frustumContainer.children.first?.removeFromParent()
        }
        let cone = ModelEntity(mesh: mesh, materials: [mat])
        cone.transform = Transform(matrix: transform)
        frustumContainer.addChild(cone)
    }

    private func detectAprilTags(in frame: ARFrame) {
        let context = withState { () -> (TerrainProject, any ProjectStore)? in
            guard !self.isDetectingTags, let project = self.activeProject, let store = self.projectStore else {
                return nil
            }
            self.isDetectingTags = true
            return (project, store)
        }
        guard let (project, store) = context else { return }

        let buffer = frame.capturedImage
        let cameraTransform = frame.camera.transform

        Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            defer { self.withState { self.isDetectingTags = false } }

            let tags = await self.tagDetector.detectTargets(in: buffer)
            guard !tags.isEmpty else { return }

            let newTagIDs: [Int] = self.withState {
                var added: [Int] = []
                for tag in tags where !self.detectedTagIDs.contains(tag.id) {
                    self.detectedTagIDs.insert(tag.id)
                    added.append(tag.id)
                }
                return added
            }
            guard !newTagIDs.isEmpty else { return }

            let camPos = SIMD3<Float>(cameraTransform.columns.3.x, cameraTransform.columns.3.y, cameraTransform.columns.3.z)
            let forward = -SIMD3<Float>(cameraTransform.columns.2.x, cameraTransform.columns.2.y, cameraTransform.columns.2.z)
            let estPos = camPos + simd_normalize(forward) * 1.5

            // Marked `isEstimated = true` and `isEnabled = false` so visual tag sightings NEVER
            // pollute 7-parameter Umeyama geodetic fitting without true PnP pose.
            let newlyAdded = newTagIDs.map { tagID in
                ControlPoint(
                    label: "Tag-\(tagID)（待标定）",
                    tagID: tagID,
                    localPosition: [Double(estPos.x), Double(estPos.y), Double(estPos.z)],
                    isEnabled: false,
                    isEstimated: true,
                    source: .aprilTag
                )
            }

            await MainActor.run { self.impactTagDetected.impactOccurred() }
            do {
                var record = try await store.loadCalibration(for: project)
                record.controlPoints.append(contentsOf: newlyAdded)
                record.updatedAt = Date()
                try await store.saveCalibration(record, for: project)
                JianshanLog.capture.info("Recorded \(newlyAdded.count) estimated AprilTag sighting(s) (disabled for fitting)")
            } catch {
                JianshanLog.capture.error("Failed to save AprilTag sighting: \(error.localizedDescription, privacy: .public)")
            }
        }
    }

    private func captureFrame(_ frame: ARFrame, force: Bool) {
        let state = withState { () -> (project: TerrainProject, writer: DiskWriterActor, lastTransform: simd_float4x4?, lastTime: Date, angVel: Double, gravity: SIMD3<Float>)? in
            guard !self.isProcessingFrame, let project = self.activeProject, let writer = self.writer else {
                return nil
            }
            self.isProcessingFrame = true
            return (project, writer, self.lastCapturedTransform, self.lastCaptureTime, self.latestAngularVelocity, self.latestGravity)
        }
        guard let state else { return }

        let sharpness = KeyframeFilter.computeLaplacianVariance(pixelBuffer: frame.capturedImage)
        let lux = frame.lightEstimate.map { Double($0.ambientIntensity) }
        let elapsed = Date().timeIntervalSince(state.lastTime)
        let eval = filter.evaluate(
            currentTransform: frame.camera.transform,
            lastTransform: state.lastTransform,
            secondsSinceLastCapture: elapsed,
            sharpnessScore: sharpness,
            angularVelocityRadPerSec: state.angVel,
            ambientIntensityLux: lux
        )

        withState { self.latestOverlap = eval.estimatedOverlap }

        if let warning = eval.warning, !force {
            DispatchQueue.main.async { self.impactWarning.impactOccurred() }
            emitTelemetry(frameCount: state.project.frameCount, warning: warning, overlap: eval.estimatedOverlap)
            withState { self.isProcessingFrame = false }
            return
        }

        guard force || eval.shouldCapture else {
            withState { self.isProcessingFrame = false }
            return
        }

        let transform = frame.camera.transform
        withState {
            self.lastCapturedTransform = transform
            self.lastCaptureTime = Date()
        }
        Task { @MainActor [weak self] in
            self?.addSubtleCameraFrustum(at: transform)
        }

        let transformArray = flatten4x4(transform)
        let intrinsicsArray = flatten3x3(frame.camera.intrinsics)
        let gravityArray = [state.gravity.x, state.gravity.y, state.gravity.z]
        let lensPosition = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)?.lensPosition ?? 0.5

        // Encode CVPixelBuffer -> Data immediately so ARKit's buffer pool is released before disk I/O
        let encoded: (imageData: Data, thumbnailData: Data?)
        do {
            encoded = try DiskWriterActor.encodeFrameData(
                pixelBuffer: frame.capturedImage,
                needsThumbnail: state.project.thumbnailRelativePath == nil
            )
        } catch {
            JianshanLog.capture.error("Frame encoding failed: \(error.localizedDescription, privacy: .public)")
            emitTelemetry(frameCount: state.project.frameCount, warning: .motionBlur, overlap: eval.estimatedOverlap)
            withState { self.isProcessingFrame = false }
            return
        }

        let writer = state.writer
        let projectSnapshot = state.project
        let angVel = state.angVel

        Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            defer { self.withState { self.isProcessingFrame = false } }
            do {
                let (updated, _) = try await writer.writeEncodedKeyframe(
                    imageData: encoded.imageData,
                    thumbnailData: encoded.thumbnailData,
                    cameraTransform: transformArray,
                    intrinsics: intrinsicsArray,
                    gravityVector: gravityArray,
                    sharpnessScore: sharpness,
                    angularVelocity: angVel,
                    estimatedOverlap: eval.estimatedOverlap,
                    focusLensPosition: lensPosition,
                    to: projectSnapshot
                )
                self.withState { self.activeProject = updated }
                await MainActor.run { self.impactCapture.impactOccurred() }
                self.onProjectUpdated?(updated)
                self.emitTelemetry(frameCount: updated.frameCount, warning: eval.warning, overlap: eval.estimatedOverlap)
            } catch {
                JianshanLog.capture.error("Keyframe disk write failed: \(error.localizedDescription, privacy: .public)")
                let currentCount = self.withState { self.activeProject?.frameCount ?? projectSnapshot.frameCount }
                self.emitTelemetry(frameCount: currentCount, warning: .motionBlur, overlap: eval.estimatedOverlap)
            }
        }
    }

    private func emitTelemetry(frameCount: Int, warning: CaptureQualityWarning?, overlap: Double) {
        let thermal = ProcessInfo.processInfo.thermalState
        let finalWarning = (thermal == .serious || thermal == .critical) ? .thermalHigh : warning
        let stats = pointTracker.fastStats()
        let tags = withState { Array(self.detectedTagIDs).sorted() }
        onTelemetryUpdate?(CaptureTelemetry(
            capturedFrames: frameCount,
            warning: finalWarning,
            estimatedOverlap: overlap,
            thermalState: thermal,
            detectedTagIDs: tags,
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

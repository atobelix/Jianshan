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
    public var isPlaneCalibrated: Bool

    public init(
        capturedFrames: Int = 0,
        warning: CaptureQualityWarning? = nil,
        estimatedOverlap: Double = 1.0,
        thermalState: ProcessInfo.ThermalState = .nominal,
        detectedTagIDs: [Int] = [],
        verifiedPointCount: Int = 0,
        coverageAreaSqMeters: Double = 0.0,
        isPlaneCalibrated: Bool = false
    ) {
        self.capturedFrames = capturedFrames
        self.warning = warning
        self.estimatedOverlap = estimatedOverlap
        self.thermalState = thermalState
        self.detectedTagIDs = detectedTagIDs
        self.verifiedPointCount = verifiedPointCount
        self.coverageAreaSqMeters = coverageAreaSqMeters
        self.isPlaneCalibrated = isPlaneCalibrated
    }
}

/// Manages ARWorldTrackingConfiguration with adaptive auto-focus (per-frame intrinsics recorded),
/// dwell-based refinement capture, continuous hydrodynamic-style triangulated wireframe surface
/// fitting (`ARPlaneAnchor.geometry` with dual-state translucent-blue -> thin-wireframe transparent
/// transition), and thread-safe multi-view cross-validated RGB point tracking.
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
    private let planeMeshContainer = Entity()
    private let frustumContainer = Entity()

    // MainActor-only visual caches for continuous triangulated plane wireframes
    private var planeEntities: [UUID: (root: Entity, fill: ModelEntity, wire: ModelEntity, updates: Int)] = [:]
    private var sharedFrustumMesh: MeshResource?
    private var sharedFrustumMaterial: UnlitMaterial?
    private var unscannedFillMaterial: UnlitMaterial?
    private var fittedFillMaterial: UnlitMaterial?
    private var unscannedWireMaterial: UnlitMaterial?
    private var fittedWireMaterial: UnlitMaterial?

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
    private var calibratedPlanePoints: [UUID: [SIMD3<Float>]] = [:]
    private var frameCounter: Int = 0
    private var isProcessingFrame = false
    private var isDetectingTags = false

    public override init() {
        super.init()
        session.delegate = self
        overlayAnchor.addChild(planeMeshContainer)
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
        setupSharedVisualResources()
    }

    @MainActor
    private func setupSharedVisualResources() {
        // Hollow 3D wireframe camera frustum (8 thin edges) instead of flat paper triangles
        let w: Float = 0.022, h: Float = 0.015, d: Float = -0.042
        let apex = SIMD3<Float>(0, 0, 0)
        let c0 = SIMD3<Float>(-w,  h, d), c1 = SIMD3<Float>( w,  h, d)
        let c2 = SIMD3<Float>( w, -h, d), c3 = SIMD3<Float>(-w, -h, d)
        let edges: [(SIMD3<Float>, SIMD3<Float>)] = [
            (apex, c0), (apex, c1), (apex, c2), (apex, c3),
            (c0, c1), (c1, c2), (c2, c3), (c3, c0)
        ]
        var pos: [SIMD3<Float>] = []
        var idx: [UInt32] = []
        let r: Float = 0.0009
        for (a, b) in edges {
            let dir = simd_normalize(b - a)
            let ref = abs(dir.y) < 0.9 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
            let u = simd_normalize(simd_cross(dir, ref)) * r
            let v = simd_normalize(simd_cross(dir, u)) * r
            let base = UInt32(pos.count)
            pos.append(contentsOf: [a - u, a + u, b + u, b - u, a - v, a + v, b + v, b - v])
            idx.append(contentsOf: [
                base, base + 1, base + 2, base, base + 2, base + 3,
                base, base + 2, base + 1, base, base + 3, base + 2,
                base + 4, base + 5, base + 6, base + 4, base + 6, base + 7,
                base + 4, base + 6, base + 5, base + 4, base + 7, base + 6
            ])
        }
        var desc = MeshDescriptor(name: "WireframeFrustum")
        desc.positions = MeshBuffers.Positions(pos)
        desc.primitives = .triangles(idx)
        sharedFrustumMesh = try? MeshResource.generate(from: [desc])

        var fMat = UnlitMaterial(color: UIColor(red: 0.30, green: 0.90, blue: 0.84, alpha: 0.50))
        fMat.blending = .transparent(opacity: 0.50)
        sharedFrustumMaterial = fMat

        // Dual-state ocean-simulation triangulated mesh materials:
        // Newly discovered / unfitted -> soft translucent ocean blue
        var uFill = UnlitMaterial(color: UIColor(red: 0.14, green: 0.56, blue: 0.98, alpha: 0.18))
        uFill.blending = .transparent(opacity: 0.18)
        unscannedFillMaterial = uFill

        var uWire = UnlitMaterial(color: UIColor(red: 0.48, green: 0.82, blue: 1.0, alpha: 0.65))
        uWire.blending = .transparent(opacity: 0.65)
        unscannedWireMaterial = uWire

        // Stabilized / fitted -> ultra-transparent fill + razor-thin cyan-white triangular wireframe
        var fitFill = UnlitMaterial(color: UIColor(red: 0.20, green: 0.90, blue: 0.85, alpha: 0.02))
        fitFill.blending = .transparent(opacity: 0.02)
        fittedFillMaterial = fitFill

        var fitWire = UnlitMaterial(color: UIColor(red: 0.78, green: 0.98, blue: 1.0, alpha: 0.72))
        fitWire.blending = .transparent(opacity: 0.72)
        fittedWireMaterial = fitWire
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
            self.calibratedPlanePoints.removeAll()
            self.frameCounter = 0
            self.isProcessingFrame = false
            self.isDetectingTags = false
        }
        pointTracker.reset()

        Task { @MainActor [weak self] in
            self?.planeMeshContainer.children.removeAll()
            self?.planeEntities.removeAll()
            self?.frustumContainer.children.removeAll()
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
        var verified = pointTracker.verifiedPoints()
        // Merge Apple-Measure-calibrated ARPlaneAnchor metric vertices as high-confidence scale anchors
        let planeWorldPts = withState { self.calibratedPlanePoints.values.flatMap { $0 } }
        for wp in planeWorldPts {
            verified.append(VerifiedColoredPoint(position: wp, color: SIMD3<UInt8>(160, 165, 160), observations: 8))
        }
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
    }

    public func setAutoCapture(_ enabled: Bool) {
        withState { self.isAutoCapture = enabled }
    }

    /// Requests a manual keyframe shot to be executed safely on ARKit's delegate queue on the next frame.
    public func triggerManualShot() {
        withState { self.pendingManualShot = true }
    }

    // MARK: - Continuous Triangulated Wireframe Fitting (ARPlaneAnchor.geometry)

    public func session(_ session: ARSession, didAdd anchors: [ARAnchor]) {
        let planes = anchors.compactMap { $0 as? ARPlaneAnchor }
        guard !planes.isEmpty else { return }
        let snapshots = planes.map { PlaneSnapshot(anchor: $0) }
        recordCalibratedPlaneAnchors(snapshots)
        Task { @MainActor [weak self] in
            for snap in snapshots { self?.upsertPlaneWireframe(snap) }
        }
    }

    public func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) {
        let planes = anchors.compactMap { $0 as? ARPlaneAnchor }
        guard !planes.isEmpty else { return }
        let snapshots = planes.map { PlaneSnapshot(anchor: $0) }
        recordCalibratedPlaneAnchors(snapshots)
        Task { @MainActor [weak self] in
            for snap in snapshots { self?.upsertPlaneWireframe(snap) }
        }
    }

    public func session(_ session: ARSession, didRemove anchors: [ARAnchor]) {
        let ids = anchors.compactMap { ($0 as? ARPlaneAnchor)?.identifier }
        guard !ids.isEmpty else { return }
        withState {
            for id in ids { self.calibratedPlanePoints.removeValue(forKey: id) }
        }
        Task { @MainActor [weak self] in
            for id in ids {
                self?.planeEntities[id]?.root.removeFromParent()
                self?.planeEntities.removeValue(forKey: id)
            }
        }
    }

    private func recordCalibratedPlaneAnchors(_ snapshots: [PlaneSnapshot]) {
        withState {
            for snap in snapshots {
                let strideStep = max(1, snap.vertices.count / 64)
                var worldPts: [SIMD3<Float>] = []
                worldPts.reserveCapacity(min(snap.vertices.count, 64))
                for i in stride(from: 0, to: snap.vertices.count, by: strideStep) {
                    let v = snap.vertices[i]
                    let h = snap.transform * SIMD4<Float>(v.x, v.y, v.z, 1.0)
                    worldPts.append(SIMD3<Float>(h.x, h.y, h.z))
                }
                self.calibratedPlanePoints[snap.id] = worldPts
            }
        }
    }

    private struct PlaneSnapshot: Sendable {
        let id: UUID
        let transform: simd_float4x4
        let vertices: [SIMD3<Float>]
        let triangleIndices: [Int16]

        init(anchor: ARPlaneAnchor) {
            self.id = anchor.identifier
            self.transform = anchor.transform
            let g = anchor.geometry
            self.vertices = Array(g.vertices)
            self.triangleIndices = Array(g.triangleIndices)
        }
    }

    @MainActor
    private func upsertPlaneWireframe(_ snap: PlaneSnapshot) {
        guard snap.vertices.count >= 3, snap.triangleIndices.count >= 3 else { return }
        let prevUpdates = planeEntities[snap.id]?.updates ?? 0
        let nextUpdates = prevUpdates + 1
        // Throttle geometry rebuilds after initial fit to stay silky-smooth at 60fps
        if prevUpdates > 0 && nextUpdates % 3 != 0 && nextUpdates != 6 {
            planeEntities[snap.id]?.root.transform = Transform(matrix: snap.transform)
            planeEntities[snap.id]?.updates = nextUpdates
            return
        }

        let isFitted = nextUpdates >= 6
        guard let fillMesh = Self.buildPlaneFillMesh(vertices: snap.vertices, triIndices: snap.triangleIndices),
              let wireMesh = Self.buildPlaneWireframeMesh(vertices: snap.vertices, triIndices: snap.triangleIndices) else {
            return
        }

        let fillMat = (isFitted ? fittedFillMaterial : unscannedFillMaterial) ?? UnlitMaterial(color: .clear)
        let wireMat = (isFitted ? fittedWireMaterial : unscannedWireMaterial) ?? UnlitMaterial(color: .white)

        if var existing = planeEntities[snap.id] {
            existing.root.transform = Transform(matrix: snap.transform)
            existing.fill.model?.mesh = fillMesh
            existing.fill.model?.materials = [fillMat]
            existing.wire.model?.mesh = wireMesh
            existing.wire.model?.materials = [wireMat]
            existing.updates = nextUpdates
            planeEntities[snap.id] = existing
        } else {
            let root = Entity()
            root.transform = Transform(matrix: snap.transform)
            let fillEntity = ModelEntity(mesh: fillMesh, materials: [fillMat])
            let wireEntity = ModelEntity(mesh: wireMesh, materials: [wireMat])
            root.addChild(fillEntity)
            root.addChild(wireEntity)
            planeMeshContainer.addChild(root)
            planeEntities[snap.id] = (root, fillEntity, wireEntity, nextUpdates)
        }
    }

    private static func buildPlaneFillMesh(vertices: [SIMD3<Float>], triIndices: [Int16]) -> MeshResource? {
        var indices: [UInt32] = []
        indices.reserveCapacity(triIndices.count * 2)
        for i in stride(from: 0, to: triIndices.count - 2, by: 3) {
            let a = UInt32(triIndices[i]), b = UInt32(triIndices[i + 1]), c = UInt32(triIndices[i + 2])
            indices.append(contentsOf: [a, b, c, a, c, b])
        }
        var desc = MeshDescriptor(name: "PlaneFill")
        desc.positions = MeshBuffers.Positions(vertices)
        desc.primitives = .triangles(indices)
        return try? MeshResource.generate(from: [desc])
    }

    /// Generates a razor-thin continuous triangular wireframe ribbon mesh (0.65mm half-width, <0.5mm on screen)
    /// with midpoint subdivision down to ~9cm edge length for fine hydrodynamic/FEM surface clarity.
    private static func buildPlaneWireframeMesh(vertices: [SIMD3<Float>], triIndices: [Int16]) -> MeshResource? {
        var tris: [(SIMD3<Float>, SIMD3<Float>, SIMD3<Float>)] = []
        tris.reserveCapacity(triIndices.count)
        for i in stride(from: 0, to: triIndices.count - 2, by: 3) {
            let i0 = Int(triIndices[i]), i1 = Int(triIndices[i + 1]), i2 = Int(triIndices[i + 2])
            guard i0 < vertices.count, i1 < vertices.count, i2 < vertices.count else { continue }
            tris.append((vertices[i0], vertices[i1], vertices[i2]))
        }

        // Subdivide coarse ARKit triangles (up to 2 passes) so triangles stay fine (~8-10cm) like an ocean FEM grid
        for _ in 0..<2 {
            var refined: [(SIMD3<Float>, SIMD3<Float>, SIMD3<Float>)] = []
            refined.reserveCapacity(tris.count * 2)
            for (a, b, c) in tris {
                let maxEdge = max(simd_distance(a, b), max(simd_distance(b, c), simd_distance(c, a)))
                if maxEdge > 0.11 && refined.count < 1600 {
                    let ab = (a + b) * 0.5, bc = (b + c) * 0.5, ca = (c + a) * 0.5
                    refined.append((a, ab, ca))
                    refined.append((ab, b, bc))
                    refined.append((ca, bc, c))
                    refined.append((ab, bc, ca))
                } else {
                    refined.append((a, b, c))
                }
            }
            tris = refined
        }

        struct QuantEdge: Hashable { let ax: Int32; let az: Int32; let bx: Int32; let bz: Int32 }
        var seenEdges: Set<QuantEdge> = []
        seenEdges.reserveCapacity(tris.count * 2)

        let halfW: Float = 0.00065
        let lift = SIMD3<Float>(0, 0.0012, 0)
        var pos: [SIMD3<Float>] = []
        var idx: [UInt32] = []
        pos.reserveCapacity(tris.count * 6)
        idx.reserveCapacity(tris.count * 18)

        for (va, vb, vc) in tris {
            for (p0, p1) in [(va, vb), (vb, vc), (vc, va)] {
                let q0x = Int32((p0.x * 200).rounded()), q0z = Int32((p0.z * 200).rounded())
                let q1x = Int32((p1.x * 200).rounded()), q1z = Int32((p1.z * 200).rounded())
                let key = (q0x < q1x || (q0x == q1x && q0z <= q1z))
                    ? QuantEdge(ax: q0x, az: q0z, bx: q1x, bz: q1z)
                    : QuantEdge(ax: q1x, az: q1z, bx: q0x, bz: q0z)
                guard seenEdges.insert(key).inserted else { continue }

                let a = p0 + lift
                let b = p1 + lift
                let d = b - a
                guard simd_length(d) > 0.008 else { continue }
                let perp = simd_normalize(SIMD3<Float>(-d.z, 0, d.x)) * halfW
                let base = UInt32(pos.count)
                pos.append(contentsOf: [a - perp, a + perp, b + perp, b - perp])
                idx.append(contentsOf: [
                    base, base + 1, base + 2, base, base + 2, base + 3,
                    base, base + 2, base + 1, base, base + 3, base + 2
                ])
            }
        }
        guard !pos.isEmpty else { return nil }
        var desc = MeshDescriptor(name: "PlaneWireframe")
        desc.positions = MeshBuffers.Positions(pos)
        desc.primitives = .triangles(idx)
        return try? MeshResource.generate(from: [desc])
    }

    // MARK: - ARFrame Updates & Keyframe Capture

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
        let (tags, calibrated) = withState { (Array(self.detectedTagIDs).sorted(), !self.calibratedPlanePoints.isEmpty) }
        onTelemetryUpdate?(CaptureTelemetry(
            capturedFrames: frameCount,
            warning: finalWarning,
            estimatedOverlap: overlap,
            thermalState: thermal,
            detectedTagIDs: tags,
            verifiedPointCount: stats.verifiedCount,
            coverageAreaSqMeters: stats.coverageAreaSqMeters,
            isPlaneCalibrated: calibrated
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

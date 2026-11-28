import Foundation
import ARKit
import CoreMotion
import CoreImage
import AVFoundation
import UIKit
import simd
import JianshanDomain
import GeodesyEngine
import SpatialFusionCore
import DepthKit

public struct CaptureTelemetry: Sendable {
    public var capturedFrames: Int
    public var warning: CaptureQualityWarning?
    public var estimatedOverlap: Double
    public var thermalState: ProcessInfo.ThermalState
    public var detectedTagIDs: [Int]
    public var verifiedPointCount: Int
    public var coverageAreaSqMeters: Double
    public var isPlaneCalibrated: Bool
    /// Non-blocking VIO baseline calibration progress in [0.0, 1.0] (target: 0.25m path + 25 anchors).
    public var baselineProgress: Double
    public var activeLiveChunks: Int
    public var isExposureLocked: Bool

    public init(
        capturedFrames: Int = 0,
        warning: CaptureQualityWarning? = nil,
        estimatedOverlap: Double = 1.0,
        thermalState: ProcessInfo.ThermalState = .nominal,
        detectedTagIDs: [Int] = [],
        verifiedPointCount: Int = 0,
        coverageAreaSqMeters: Double = 0.0,
        isPlaneCalibrated: Bool = false,
        baselineProgress: Double = 0.0,
        activeLiveChunks: Int = 0,
        isExposureLocked: Bool = false
    ) {
        self.capturedFrames = capturedFrames
        self.warning = warning
        self.estimatedOverlap = estimatedOverlap
        self.thermalState = thermalState
        self.detectedTagIDs = detectedTagIDs
        self.verifiedPointCount = verifiedPointCount
        self.coverageAreaSqMeters = coverageAreaSqMeters
        self.isPlaneCalibrated = isPlaneCalibrated
        self.baselineProgress = baselineProgress
        self.activeLiveChunks = activeLiveChunks
        self.isExposureLocked = isExposureLocked
    }
}

/// Refactored AR capture coordinator (RFC v2.0 §5.1, §6.1):
/// - Drives a SINGLE `LiveScanMetalView` (`MTKView`) with zero `ARView` / zero `ARPlaneAnchor` mesh shards.
/// - Event-driven ANE depth stream (>5 cm or >5° or keyframe; <0.5 Hz when stationary) feeding
///   `SpatialFusionCore.TSDFFusionEngine` (4 cm unified progress mesh) + LiDAR fast path when available.
/// - Records v2 exposure metadata, optional AE/AWB lock, cached Float16 keyframe disparity, and `scale_priors.bin`.
public final class ARCaptureCoordinator: NSObject, ARSessionDelegate, @unchecked Sendable {
    public let session = ARSession()
    public var onTelemetryUpdate: (@Sendable (CaptureTelemetry) -> Void)?
    public var onProjectUpdated: (@Sendable (TerrainProject) -> Void)?

    private weak var liveMetalView: LiveScanMetalView?
    private let filter = KeyframeFilter()
    private let pointTracker = FeaturePointTracker(minObservations: 3, maxStdDevMeters: 0.06)
    private let tagDetector: any FiducialTargetDetector = VisionAprilTagDetector()
    private let depthEstimator = OrientedDepthEstimator()
    private let onlineScale = OnlineScaleTracker(emaAlpha: 0.35)
    private let liveFusion = TSDFFusionEngine(voxelSize: 0.018, maxChunks: 8192)
    private let liveCIContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])
    private let motionManager = CMMotionManager()
    private let impactCapture = UIImpactFeedbackGenerator(style: .light)
    private let impactWarning = UIImpactFeedbackGenerator(style: .medium)
    private let impactTagDetected = UIImpactFeedbackGenerator(style: .heavy)

    private let stateLock = NSLock()
    private var writer: DiskWriterActor?
    private var projectStore: (any ProjectStore)?
    private var activeProject: TerrainProject?
    private var lastCapturedTransform: simd_float4x4?
    private var lastDepthTransform: simd_float4x4?
    private var lastDepthTime: Date = .distantPast
    private var lastCaptureTime: Date = .distantPast
    private var capturedFrustums: [simd_float4x4] = []
    private var latestCachedDisparity: DisparityMap?
    private var horizontalPlaneHeights: [UUID: Double] = [:]
    private var isRecording = false
    private var isAutoCapture = true
    private var isExposureLocked = false
    private var hasLiDARDepth = false
    private var pendingManualShot = false
    private var latestAngularVelocity: Double = 0.0
    private var latestGravity = SIMD3<Float>(0, -1, 0)
    private var latestOverlap: Double = 1.0
    private var latestCenterDepth: Float = 1.0
    private var activeLiveChunks: Int = 0
    private var detectedTagIDs: Set<Int> = []
    private var frameCounter: Int = 0
    private var isProcessingFrame = false
    private var isInferringDepth = false
    private var isDetectingTags = false

    public override init() {
        super.init()
        session.delegate = self
    }

    private func withState<T>(_ body: () -> T) -> T {
        stateLock.lock()
        defer { stateLock.unlock() }
        return body()
    }

    @MainActor
    public func attachMetalView(_ view: LiveScanMetalView) {
        self.liveMetalView = view
    }

    public func startSession(
        project: TerrainProject,
        projectStore: any ProjectStore,
        existingFrameCount: Int = 0
    ) {
        let newWriter = DiskWriterActor(projectStore: projectStore, startingIndex: max(project.frameCount, existingFrameCount) + 1)
        let supportsLiDAR = ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth)
        withState {
            self.activeProject = project
            self.projectStore = projectStore
            self.writer = newWriter
            self.lastCapturedTransform = nil
            self.lastDepthTransform = nil
            self.lastDepthTime = .distantPast
            self.lastCaptureTime = .distantPast
            self.capturedFrustums.removeAll()
            self.latestCachedDisparity = nil
            self.horizontalPlaneHeights.removeAll()
            self.isRecording = false
            self.isExposureLocked = false
            self.hasLiDARDepth = supportsLiDAR
            self.pendingManualShot = false
            self.latestOverlap = 1.0
            self.latestCenterDepth = 1.0
            self.activeLiveChunks = 0
            self.detectedTagIDs.removeAll()
            self.frameCounter = 0
            self.isProcessingFrame = false
            self.isInferringDepth = false
            self.isDetectingTags = false
        }
        pointTracker.reset()
        Task {
            await liveFusion.reset()
            await onlineScale.reset()
        }
        Task { @MainActor [weak self] in
            self?.liveMetalView?.updateUnifiedMesh(UnifiedLiveMeshSnapshot())
            self?.liveMetalView?.updateFrustums([])
        }

        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.planeDetection = [.horizontal] // Height prior only (Tier-C fallback); never rendered as plane shards
        config.isAutoFocusEnabled = true
        config.environmentTexturing = .none
        if supportsLiDAR {
            config.frameSemantics.insert(.smoothedSceneDepth)
        }
        if let hiResFmt = ARWorldTrackingConfiguration.recommendedVideoFormatForHighResolutionFrameCapturing {
            config.videoFormat = hiResFmt
        }
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        JianshanLog.capture.info("Live single-MTKView AR session started (LiDAR=\(supportsLiDAR))")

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

    public func toggleExposureLock() {
        let desiredLock = withState { () -> Bool in
            self.isExposureLocked.toggle()
            return self.isExposureLocked
        }
        if let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera {
            do {
                try device.lockForConfiguration()
                if device.isExposureModeSupported(desiredLock ? .locked : .continuousAutoExposure) {
                    device.exposureMode = desiredLock ? .locked : .continuousAutoExposure
                }
                if device.isWhiteBalanceModeSupported(desiredLock ? .locked : .continuousAutoWhiteBalance) {
                    device.whiteBalanceMode = desiredLock ? .locked : .continuousAutoWhiteBalance
                }
                device.unlockForConfiguration()
            } catch {
                JianshanLog.capture.notice("Exposure lock toggle skipped: \(error.localizedDescription, privacy: .public)")
            }
        }
        if let project = withState({ self.activeProject }) {
            emitTelemetry(frameCount: project.frameCount, warning: nil, overlap: withState { self.latestOverlap })
        }
    }

    public func stopSessionAndFlush() async -> TerrainProject? {
        let snapshot = withState { () -> (TerrainProject?, DiskWriterActor?, (any ProjectStore)?, Bool, [Double]) in
            self.isRecording = false
            self.pendingManualShot = false
            return (self.activeProject, self.writer, self.projectStore, self.hasLiDARDepth, Array(self.horizontalPlaneHeights.values))
        }
        session.pause()
        motionManager.stopDeviceMotionUpdates()

        guard let project = snapshot.0, let writer = snapshot.1 else { return snapshot.0 }
        let verified = pointTracker.verifiedPoints()

        // Persist v2 versioned scale_priors.bin (reusable by DepthKit & Cloud COLMAP)
        if let store = snapshot.2 {
            let bundleURL = await store.projectBundleURL(for: project)
            let priors = pointTracker.exportScalePriorBundle(
                hasLiDARDepth: snapshot.3,
                horizontalPlaneHeights: snapshot.4
            )
            try? SessionRecorderAndReplayer.writeScalePriors(priors, to: bundleURL)
        }

        guard !verified.isEmpty else { return project }
        do {
            let updated = try await writer.writeVerifiedRGBCloud(verified, to: project)
            withState { self.activeProject = updated }
            onProjectUpdated?(updated)
            return updated
        } catch {
            JianshanLog.capture.error("Failed to flush verified RGB cloud: \(error.localizedDescription, privacy: .public)")
            return project
        }
    }

    public func setRecording(_ enabled: Bool) {
        withState { self.isRecording = enabled }
        liveMetalView?.setScanningActive(enabled)
    }

    public func triggerManualShot() {
        withState { self.pendingManualShot = true }
    }

    // MARK: - ARSessionDelegate (Plane height prior only; zero plane mesh entities)

    public func session(_ session: ARSession, didAdd anchors: [ARAnchor]) {
        recordPlaneHeights(anchors)
    }

    public func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) {
        recordPlaneHeights(anchors)
    }

    private func recordPlaneHeights(_ anchors: [ARAnchor]) {
        let planes = anchors.compactMap { $0 as? ARPlaneAnchor }
        guard !planes.isEmpty else { return }
        withState {
            for p in planes where p.alignment == .horizontal {
                self.horizontalPlaneHeights[p.identifier] = Double(p.transform.columns.3.y)
            }
        }
    }

    public func session(_ session: ARSession, didUpdate frame: ARFrame) {
        // 1. Always push ARFrame to single MTKView for 60fps zero-lag YCbCr background
        liveMetalView?.updateARFrame(frame)

        let tick = withState { () -> (count: Int, recording: Bool, auto: Bool, manual: Bool, busy: Bool, depthBusy: Bool, detecting: Bool, project: TerrainProject?, overlap: Double, lastDepthT: simd_float4x4?, lastDepthTime: Date, gravity: SIMD3<Float>, centerZ: Float) in
            self.frameCounter += 1
            let manual = self.pendingManualShot
            if manual { self.pendingManualShot = false }
            return (
                self.frameCounter, self.isRecording, self.isAutoCapture, manual,
                self.isProcessingFrame, self.isInferringDepth, self.isDetectingTags,
                self.activeProject, self.latestOverlap, self.lastDepthTransform,
                self.lastDepthTime, self.latestGravity, self.latestCenterDepth
            )
        }

        if tick.count % 2 == 0, let raw = frame.rawFeaturePoints {
            pointTracker.ingest(
                points: raw.points,
                identifiers: raw.identifiers,
                cameraTransform: frame.camera.transform,
                intrinsics: frame.camera.intrinsics,
                pixelBuffer: frame.capturedImage
            )
            if tick.count % 14 == 0, let project = tick.project {
                let warn: CaptureQualityWarning? = tick.centerZ < 0.35 ? .tooClose : nil
                emitTelemetry(frameCount: project.frameCount, warning: warn, overlap: tick.overlap)
            }
        }

        // Only run live depth fusion, wireframe mesh, and AprilTag detection once recording starts
        if tick.recording {
            if !tick.depthBusy && shouldTriggerLiveDepth(current: frame.camera.transform, last: tick.lastDepthT, lastTime: tick.lastDepthTime) {
                scheduleLiveDepthFusion(frame: frame, gravity: tick.gravity)
            }
            if tick.count % 20 == 0, !tick.detecting {
                detectAprilTags(in: frame)
            }
        }

        if tick.manual && !tick.busy {
            captureFrame(frame, force: true)
        } else if tick.recording && tick.auto && !tick.busy {
            captureFrame(frame, force: false)
        }
    }

    private func shouldTriggerLiveDepth(current: simd_float4x4, last: simd_float4x4?, lastTime: Date) -> Bool {
        let elapsed = Date().timeIntervalSince(lastTime)
        if elapsed < 0.18 { return false }
        guard let last else { return true }
        let p0 = SIMD3<Float>(last.columns.3.x, last.columns.3.y, last.columns.3.z)
        let p1 = SIMD3<Float>(current.columns.3.x, current.columns.3.y, current.columns.3.z)
        let trans = simd_distance(p0, p1)
        let f0 = -SIMD3<Float>(last.columns.2.x, last.columns.2.y, last.columns.2.z)
        let f1 = -SIMD3<Float>(current.columns.2.x, current.columns.2.y, current.columns.2.z)
        let angleDeg = acos(simd_clamp(simd_dot(simd_normalize(f0), simd_normalize(f1)), -1.0, 1.0)) * 180.0 / .pi
        if trans >= 0.025 || angleDeg >= 2.5 { return true }
        return elapsed >= 0.65
    }

    private func scheduleLiveDepthFusion(frame: ARFrame, gravity: SIMD3<Float>) {
        withState {
            self.isInferringDepth = true
            self.lastDepthTransform = frame.camera.transform
            self.lastDepthTime = Date()
        }

        let camTransform = frame.camera.transform
        let intrinsics = frame.camera.intrinsics
        let orientCode = OrientedDepthEstimator.orientationCode(fromGravity: gravity)
        let lidarDepthMap = frame.smoothedSceneDepth?.depthMap
        let anchors = pointTracker.verifiedPoints(maxCount: 400)
        // Bootstrap raw ARKit points during the first second before 3-frame verified anchors accumulate
        let rawFallbackPoints: [SIMD3<Float>] = anchors.count < 8 ? Array((frame.rawFeaturePoints?.points ?? []).prefix(200)) : []

        let imgW = Float(CVPixelBufferGetWidth(frame.capturedImage))
        let imgH = Float(CVPixelBufferGetHeight(frame.capturedImage))

        // Fast GPU downsample directly from CVPixelBuffer -> small CGImage (~5ms, avoids 200ms HEIC encode/decode)
        let ciCopy: CIImage?
        if lidarDepthMap == nil {
            let rawCI = CIImage(cvPixelBuffer: frame.capturedImage)
            let scale = min(1.0, 640.0 / max(Double(imgW), 1.0))
            let scaled = scale < 0.99 ? rawCI.transformed(by: CGAffineTransform(scaleX: scale, y: scale)) : rawCI
            if let cg = liveCIContext.createCGImage(scaled, from: scaled.extent) {
                ciCopy = CIImage(cgImage: cg)
            } else {
                ciCopy = nil
            }
        } else {
            ciCopy = nil
        }

        var lidarBufferCopy: (width: Int, height: Int, depths: [Float])?
        if let dMap = lidarDepthMap {
            CVPixelBufferLockBaseAddress(dMap, .readOnly)
            let w = CVPixelBufferGetWidth(dMap), h = CVPixelBufferGetHeight(dMap)
            let rb = CVPixelBufferGetBytesPerRow(dMap)
            if let base = CVPixelBufferGetBaseAddress(dMap), w > 4, h > 4 {
                var vals = [Float](repeating: 0, count: w * h)
                for y in 0..<h {
                    let row = base.advanced(by: y * rb).assumingMemoryBound(to: Float.self)
                    for x in 0..<w { vals[y * w + x] = row[x] }
                }
                lidarBufferCopy = (w, h, vals)
            }
            CVPixelBufferUnlockBaseAddress(dMap, .readOnly)
        }

        Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            defer { self.withState { self.isInferringDepth = false } }

            let fusionInput: FusionDepthInput?
            if let lidar = lidarBufferCopy {
                let sx = Float(lidar.width) / max(imgW, 1)
                let sy = Float(lidar.height) / max(imgH, 1)
                let conf = [Float](repeating: 0.95, count: lidar.width * lidar.height)
                fusionInput = FusionDepthInput(
                    width: lidar.width, height: lidar.height,
                    depths: lidar.depths, confidence: conf, rgbBytes: [],
                    camToWorld: camTransform,
                    fx: intrinsics.columns.0.x * sx, fy: intrinsics.columns.1.y * sy,
                    cx: intrinsics.columns.2.x * sx, cy: intrinsics.columns.2.y * sy,
                    isLiDAR: true
                )
            } else if let ciCopy, let rawDisp = self.depthEstimator.estimateDisparity(ciImage: ciCopy, orientationCode: orientCode) {
                // Preserve full ARKit sensor dimensions so cached Float16 disparity aligns 1:1 with camera.intrinsics
                let disp = DisparityMap(
                    width: rawDisp.width, height: rawDisp.height, values: rawDisp.values,
                    sensorWidth: Int(imgW), sensorHeight: Int(imgH)
                )
                self.withState { self.latestCachedDisparity = disp }
                let sx = Float(disp.width) / max(imgW, 1)
                let sy = Float(disp.height) / max(imgH, 1)
                let fx = intrinsics.columns.0.x * sx, fy = intrinsics.columns.1.y * sy
                let cx = intrinsics.columns.2.x * sx, cy = intrinsics.columns.2.y * sy
                let w2c = camTransform.inverse

                var pairs: [(rel: Double, invZ: Double, weight: Double)] = []
                for pt in anchors {
                    let camH = w2c * SIMD4<Float>(pt.position.x, pt.position.y, pt.position.z, 1.0)
                    let zM = Double(-camH.z)
                    guard zM > 0.25 && zM < 7.5 else { continue }
                    let u = camH.x * fx / Float(zM) + cx
                    let v = -camH.y * fy / Float(zM) + cy
                    guard u >= 2 && u < Float(disp.width - 2) && v >= 2 && v < Float(disp.height - 2) else { continue }
                    let d = Double(MetricScaleLockSolver.sampleBilinear(disp, u: u, v: v))
                    if d.isFinite && d > 1e-4 {
                        pairs.append((d, 1.0 / zM, Double(min(pt.observations, 12)) / 12.0))
                    }
                }
                if pairs.count < 6 && !rawFallbackPoints.isEmpty {
                    for p in rawFallbackPoints {
                        let camH = w2c * SIMD4<Float>(p.x, p.y, p.z, 1.0)
                        let zM = Double(-camH.z)
                        guard zM > 0.30 && zM < 5.5 else { continue }
                        let u = camH.x * fx / Float(zM) + cx
                        let v = -camH.y * fy / Float(zM) + cy
                        guard u >= 2 && u < Float(disp.width - 2) && v >= 2 && v < Float(disp.height - 2) else { continue }
                        let d = Double(MetricScaleLockSolver.sampleBilinear(disp, u: u, v: v))
                        if d.isFinite && d > 1e-4 {
                            pairs.append((d, 1.0 / zM, 0.25))
                        }
                    }
                }
                guard let (alpha, beta) = await self.onlineScale.update(disparityPairs: pairs) else { return }
                var depths = [Float](repeating: 0, count: disp.width * disp.height)
                var confs = [Float](repeating: 0.65, count: disp.width * disp.height)
                for i in 0..<depths.count {
                    let d = Double(disp.values[i])
                    guard d.isFinite && d > 1e-4 else { confs[i] = 0; continue }
                    let invZ = alpha * d + beta
                    guard invZ > 0.14 && invZ < 4.2 else { confs[i] = 0; continue }
                    depths[i] = Float(1.0 / invZ)
                }
                fusionInput = FusionDepthInput(
                    width: disp.width, height: disp.height,
                    depths: depths, confidence: confs, rgbBytes: [],
                    camToWorld: camTransform,
                    fx: fx, fy: fy, cx: cx, cy: cy, isLiDAR: false
                )
            } else {
                fusionInput = nil
            }

            guard let input = fusionInput else { return }
            // Sample center 30% median depth for too-close warning
            let cxIdx = (input.height / 2) * input.width + (input.width / 2)
            let centerZ = cxIdx < input.depths.count && input.depths[cxIdx] > 0.1 ? input.depths[cxIdx] : 1.0
            self.withState { self.latestCenterDepth = centerZ }

            _ = await self.liveFusion.integrate(input, sampleStride: 2, frameBaseWeight: 1.0, preferGPU: true)
            let snap = await self.liveFusion.extractIncrementalLiveSnapshot(minConfidenceWeight: 0.35)
            self.withState { self.activeLiveChunks = snap.activeChunkCount }
            self.liveMetalView?.updateUnifiedMesh(snap)
        }
    }

    private func detectAprilTags(in frame: ARFrame) {
        let context = withState { () -> (TerrainProject, any ProjectStore)? in
            guard !self.isDetectingTags, let project = self.activeProject, let store = self.projectStore else { return nil }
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
            if var record = try? await store.loadCalibration(for: project) {
                record.controlPoints.append(contentsOf: newlyAdded)
                record.updatedAt = Date()
                try? await store.saveCalibration(record, for: project)
            }
        }
    }

    private func captureFrame(_ frame: ARFrame, force: Bool) {
        let state = withState { () -> (project: TerrainProject, writer: DiskWriterActor, lastTransform: simd_float4x4?, lastTime: Date, angVel: Double, gravity: SIMD3<Float>, cachedDisp: DisparityMap?)? in
            guard !self.isProcessingFrame, let project = self.activeProject, let writer = self.writer else { return nil }
            self.isProcessingFrame = true
            return (project, writer, self.lastCapturedTransform, self.lastCaptureTime, self.latestAngularVelocity, self.latestGravity, self.latestCachedDisparity)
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
        let frustums: [simd_float4x4] = withState {
            self.lastCapturedTransform = transform
            self.lastCaptureTime = Date()
            self.capturedFrustums.append(transform)
            return self.capturedFrustums
        }
        liveMetalView?.updateFrustums(frustums)

        let transformArray = flatten4x4(transform)
        let intrinsicsArray = flatten3x3(frame.camera.intrinsics)
        let gravityArray = [state.gravity.x, state.gravity.y, state.gravity.z]
        let exposureDur = frame.camera.exposureDuration
        let exposureOff = frame.camera.exposureOffset
        let orientCode = OrientedDepthEstimator.orientationCode(fromGravity: state.gravity)
        let needsThumb = (state.project.thumbnailRelativePath == nil)

        let encoded: (imageData: Data, thumbnailData: Data?)
        do {
            encoded = try DiskWriterActor.encodeFrameData(pixelBuffer: frame.capturedImage, needsThumbnail: needsThumb)
        } catch {
            withState { self.isProcessingFrame = false }
            return
        }

        var depthBytes: Data?
        if let disp = state.cachedDisp {
            var d = Data(capacity: 20 + disp.values.count * 2)
            var hdr: [UInt32] = [0x4A534432, UInt32(disp.width), UInt32(disp.height), UInt32(disp.sensorWidth), UInt32(disp.sensorHeight)]
            hdr.withUnsafeBytes { d.append(contentsOf: $0) }
            var halfs = [Float16](repeating: 0, count: disp.values.count)
            for i in 0..<disp.values.count { halfs[i] = disp.values[i].isFinite ? Float16(disp.values[i]) : 0 }
            halfs.withUnsafeBytes { d.append(contentsOf: $0) }
            depthBytes = d
        }

        Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            defer { self.withState { self.isProcessingFrame = false } }
            do {
                let (updatedProject, _) = try await state.writer.writeEncodedKeyframe(
                    imageData: encoded.imageData,
                    thumbnailData: encoded.thumbnailData,
                    cameraTransform: transformArray,
                    intrinsics: intrinsicsArray,
                    gravityVector: gravityArray,
                    sharpnessScore: sharpness,
                    angularVelocity: state.angVel,
                    estimatedOverlap: eval.estimatedOverlap,
                    focusLensPosition: 0.5,
                    exposureDuration: exposureDur,
                    exposureOffset: exposureOff,
                    captureOrientationCode: orientCode,
                    depthCacheData: depthBytes,
                    to: state.project
                )
                self.withState { self.activeProject = updatedProject }
                await MainActor.run { self.impactCapture.impactOccurred() }
                self.onProjectUpdated?(updatedProject)
                self.emitTelemetry(frameCount: updatedProject.frameCount, warning: nil, overlap: eval.estimatedOverlap)
            } catch {
                JianshanLog.capture.error("Failed to write keyframe: \(error.localizedDescription, privacy: .public)")
            }
        }
    }

    private func emitTelemetry(frameCount: Int, warning: CaptureQualityWarning?, overlap: Double) {
        let stats = pointTracker.fastStats()
        let pathLen = pointTracker.vioPathLengthMeters()
        let snap = withState { (Array(self.detectedTagIDs).sorted(), self.activeLiveChunks, self.isExposureLocked) }
        let baseProg = min(1.0, max(pathLen / 0.25, Double(stats.verifiedCount) / 30.0))
        onTelemetryUpdate?(CaptureTelemetry(
            capturedFrames: frameCount,
            warning: warning,
            estimatedOverlap: overlap,
            thermalState: ProcessInfo.processInfo.thermalState,
            detectedTagIDs: snap.0,
            verifiedPointCount: stats.verifiedCount,
            coverageAreaSqMeters: stats.coverageAreaSqMeters,
            isPlaneCalibrated: baseProg >= 0.85,
            baselineProgress: baseProg,
            activeLiveChunks: snap.1,
            isExposureLocked: snap.2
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

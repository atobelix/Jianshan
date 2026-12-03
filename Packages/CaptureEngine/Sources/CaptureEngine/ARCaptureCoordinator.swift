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

/// v0.0.4 AR capture coordinator (RFC v3.0):
/// - Drives a SINGLE `LiveScanMetalView` (`MTKView`) with zero-copy YCbCr camera feed.
/// - Recording-gated pure-vision Streaming MVS + 7-level multi-resolution Gaussian Surfel preview (`LiveMVSPreviewEngine`).
/// - Records v2 exposure metadata, optional AE/AWB lock, and `scale_priors.bin`.
public final class ARCaptureCoordinator: NSObject, ARSessionDelegate, @unchecked Sendable {
    public let session = ARSession()
    public var onTelemetryUpdate: (@Sendable (CaptureTelemetry) -> Void)?
    public var onProjectUpdated: (@Sendable (TerrainProject) -> Void)?

    private weak var liveMetalView: LiveScanMetalView?
    private let filter = KeyframeFilter()
    private let pointTracker = FeaturePointTracker(minObservations: 3, maxStdDevMeters: 0.06)
    private let tagDetector: any FiducialTargetDetector = VisionAprilTagDetector()
    private var liveMVS: LiveMVSPreviewEngine?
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
        if liveMVS == nil {
            liveMVS = LiveMVSPreviewEngine(maxBacklog: 1) { [weak self] meshData in
                guard let self else { return }
                self.withState {
                    self.activeLiveChunks = meshData.activeChunkCount
                }
                self.liveMetalView?.updateLiveMesh(meshData)
            }
        }
        liveMVS?.reset()
        Task { @MainActor [weak self] in
            self?.liveMetalView?.updateLiveMesh(nil)
            self?.liveMetalView?.updateFrustums([])
        }

        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.planeDetection = [.horizontal, .vertical] // Geometric tracking prior; never rendered as plane shards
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
        liveMVS?.stopAndDrain()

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
        withState {
            self.isRecording = enabled
            if enabled && self.lastCapturedTransform == nil {
                self.pendingManualShot = true
            }
        }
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

        // Only run real 3D volumetric MVS/LiDAR mesh fusion and AprilTag detection once recording starts
        if tick.recording {
            if !tick.depthBusy && shouldTriggerLiveDepth(current: frame.camera.transform, last: tick.lastDepthT, lastTime: tick.lastDepthTime) {
                scheduleLiveDepthFusion(frame: frame)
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

    private func scheduleLiveDepthFusion(frame: ARFrame) {
        withState {
            self.isInferringDepth = true
            self.lastDepthTransform = frame.camera.transform
            self.lastDepthTime = Date()
        }
        defer { withState { self.isInferringDepth = false } }

        let camTransform = frame.camera.transform
        let kMat = frame.camera.intrinsics
        let imgW = CVPixelBufferGetWidth(frame.capturedImage)
        let imgH = CVPixelBufferGetHeight(frame.capturedImage)
        guard imgW > 16, imgH > 16 else { return }

        // Path A: Direct hardware LiDAR depth when available (Pro models)
        if let sceneDepth = frame.smoothedSceneDepth ?? frame.sceneDepth {
            let dBuf = sceneDepth.depthMap
            let dw = CVPixelBufferGetWidth(dBuf)
            let dh = CVPixelBufferGetHeight(dBuf)
            CVPixelBufferLockBaseAddress(dBuf, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(dBuf, .readOnly) }
            if let base = CVPixelBufferGetBaseAddress(dBuf) {
                let rowFloats = CVPixelBufferGetBytesPerRow(dBuf) / MemoryLayout<Float>.stride
                let ptr = base.assumingMemoryBound(to: Float.self)
                var depths = [Float](repeating: 0, count: dw * dh)
                for y in 0..<dh {
                    let srcRow = y * rowFloats
                    let dstRow = y * dw
                    for x in 0..<dw { depths[dstRow + x] = ptr[srcRow + x] }
                }
                var conf = [Float](repeating: 0.9, count: dw * dh)
                if let cBuf = sceneDepth.confidenceMap {
                    CVPixelBufferLockBaseAddress(cBuf, .readOnly)
                    defer { CVPixelBufferUnlockBaseAddress(cBuf, .readOnly) }
                    if let cBase = CVPixelBufferGetBaseAddress(cBuf) {
                        let cStride = CVPixelBufferGetBytesPerRow(cBuf)
                        let cPtr = cBase.assumingMemoryBound(to: UInt8.self)
                        for y in 0..<dh {
                            for x in 0..<dw {
                                let level = cPtr[y * cStride + x]
                                conf[y * dw + x] = level >= 2 ? 1.0 : (level == 1 ? 0.55 : 0.0)
                            }
                        }
                    }
                }
                let sx = Float(dw) / Float(imgW)
                let sy = Float(dh) / Float(imgH)
                liveMVS?.submitLiDARDepth(
                    depths: depths, confidence: conf, width: dw, height: dh,
                    fx: kMat.columns.0.x * sx, fy: kMat.columns.1.y * sy,
                    cx: kMat.columns.2.x * sx, cy: kMat.columns.2.y * sy,
                    cameraToWorld: camTransform
                )
                return
            }
        }

        // Path B: Zero-allocation direct Y-plane downsample (~256px long side, <0.2ms on ARSession thread)
        let pixelBuffer = frame.capturedImage
        guard CVPixelBufferGetPlaneCount(pixelBuffer) >= 1 else { return }
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let yBase = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else { return }
        let yW = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
        let yH = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
        let yPtr = yBase.assumingMemoryBound(to: UInt8.self)

        let scale = min(1.0, 256.0 / Double(max(yW, yH, 1)))
        let w = max(32, Int((Double(yW) * scale).rounded()))
        let h = max(32, Int((Double(yH) * scale).rounded()))
        var luma = [UInt8](repeating: 0, count: w * h)
        for dy in 0..<h {
            let sy = min(yH - 1, (dy * yH) / h)
            let srcRow = sy * yStride
            let dstRow = dy * w
            for dx in 0..<w {
                let sx = min(yW - 1, (dx * yW) / w)
                luma[dstRow + dx] = yPtr[srcRow + sx]
            }
        }
        let sx = Float(w) / Float(imgW)
        let sy = Float(h) / Float(imgH)
        liveMVS?.submitPureVisionFrame(
            luma: luma,
            width: w,
            height: h,
            fx: kMat.columns.0.x * sx,
            fy: kMat.columns.1.y * sy,
            cx: kMat.columns.2.x * sx,
            cy: kMat.columns.2.y * sy,
            cameraToWorld: camTransform
        )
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
        let state = withState { () -> (project: TerrainProject, writer: DiskWriterActor, lastTransform: simd_float4x4?, lastTime: Date, angVel: Double, gravity: SIMD3<Float>)? in
            guard !self.isProcessingFrame, let project = self.activeProject, let writer = self.writer else { return nil }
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
        let orientCode: Int = abs(state.gravity.x) > abs(state.gravity.y) ? (state.gravity.x > 0 ? 2 : 1) : (state.gravity.y > 0 ? 3 : 0)
        let needsThumb = (state.project.thumbnailRelativePath == nil)

        let encoded: (imageData: Data, thumbnailData: Data?)
        do {
            encoded = try DiskWriterActor.encodeFrameData(pixelBuffer: frame.capturedImage, needsThumbnail: needsThumb)
        } catch {
            withState { self.isProcessingFrame = false }
            return
        }

        let depthBytes: Data? = nil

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
                if updatedProject.frameCount == 12 && !self.withState({ self.isExposureLocked }) {
                    self.lockExposureAndFocusIfSupported()
                }
                await MainActor.run { self.impactCapture.impactOccurred() }
                self.onProjectUpdated?(updatedProject)
                self.emitTelemetry(frameCount: updatedProject.frameCount, warning: nil, overlap: eval.estimatedOverlap)
            } catch {
                JianshanLog.capture.error("Failed to write keyframe: \(error.localizedDescription, privacy: .public)")
            }
        }
    }

    private func lockExposureAndFocusIfSupported() {
        guard let device = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera else { return }
        do {
            try device.lockForConfiguration()
            if device.isExposureModeSupported(.locked) {
                device.exposureMode = .locked
            }
            if device.isWhiteBalanceModeSupported(.locked) {
                device.whiteBalanceMode = .locked
            }
            if device.isFocusModeSupported(.locked) {
                device.focusMode = .locked
            }
            device.unlockForConfiguration()
            withState { self.isExposureLocked = true }
        } catch {
            JianshanLog.capture.notice("Auto exposure/focus lock skipped: \(error.localizedDescription, privacy: .public)")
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

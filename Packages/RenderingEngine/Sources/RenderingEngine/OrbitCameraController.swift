import Foundation
import CoreGraphics
import simd
import SpatialFusionCore

/// Immutable, Sendable projection snapshot for thread-safe 2D screen-space overlay rendering.
public struct ViewportProjectionSnapshot: Sendable {
    public let inverseViewMatrix: simd_float4x4
    public let fovYRadians: Float
    public let nearPlane: Float
    public let centerOffset: SIMD3<Float>

    public init(
        inverseViewMatrix: simd_float4x4,
        fovYRadians: Float,
        nearPlane: Float,
        centerOffset: SIMD3<Float>
    ) {
        self.inverseViewMatrix = inverseViewMatrix
        self.fovYRadians = fovYRadians
        self.nearPlane = nearPlane
        self.centerOffset = centerOffset
    }

    public func projectLocalPoint(_ localPoint: [Double], in viewportSize: CGSize) -> CGPoint? {
        guard localPoint.count == 3, viewportSize.width > 1, viewportSize.height > 1 else { return nil }
        let p = SIMD3<Float>(Float(localPoint[0]), Float(localPoint[1]), Float(localPoint[2])) - centerOffset
        let camH = inverseViewMatrix * SIMD4<Float>(p.x, p.y, p.z, 1.0)
        let z = -camH.z
        guard z > nearPlane * 0.5 else { return nil }
        let tanHalf = tan(fovYRadians * 0.5)
        let aspect = max(Float(viewportSize.width / viewportSize.height), 0.2)
        let nx = camH.x / (z * tanHalf * aspect)
        let ny = camH.y / (z * tanHalf)
        guard nx.isFinite, ny.isFinite else { return nil }
        return CGPoint(
            x: CGFloat((nx + 1.0) * 0.5) * viewportSize.width,
            y: CGFloat((1.0 - ny) * 0.5) * viewportSize.height
        )
    }
}

/// Surface-snapping orbit camera controller (RFC v2.0 §5.5.1, Review Item H):
/// - `@MainActor`-isolated to match RealityKit/UIKit gesture & display-link threading.
/// - Keeps the 3D model fixed at scale = 1 (zero scale pollution on raycasts/measurements).
/// - Uses Arcball/Turntable blended quaternion incremental rotation so yaw stays upright near the horizon
///   and never degenerates when inspecting straight over the top pole.
/// - Supports smooth exponential angular-velocity inertia damping after finger lift.
/// - Dynamic `near` / `far` clipping planes prevent near-plane clipping when zooming into fine details.
@MainActor
public final class OrbitCameraController {
    public private(set) var pivot: SIMD3<Float> = .zero
    public private(set) var distance: Float = 1.8
    public private(set) var orientation: simd_quatf = simd_quatf(angle: 0.38, axis: SIMD3<Float>(1, 0, 0))
    public private(set) var modelRadius: Float = 1.0
    public private(set) var modelCenter: SIMD3<Float> = .zero
    public var fovYRadians: Float = 55.0 * .pi / 180.0

    /// Remaining screen-space orbit angular velocity (px/sec) for post-release inertia damping.
    public private(set) var inertiaVelocity: SIMD2<Float> = .zero

    public init() {}

    /// Fits camera cleanly around a newly loaded mesh bounding box.
    public func fit(center: SIMD3<Float>, radius: Float) {
        self.modelCenter = center
        self.modelRadius = max(0.15, radius)
        self.pivot = center
        self.distance = max(0.35, self.modelRadius * 2.15)
        self.orientation = simd_quatf(angle: -0.35, axis: SIMD3<Float>(1, 0, 0))
        self.inertiaVelocity = .zero
    }

    public func reset() {
        fit(center: modelCenter, radius: modelRadius)
    }

    /// Dynamic near/far planes scaled to current camera distance (prevents close-up clipping).
    public var dynamicClipPlanes: (near: Float, far: Float) {
        let near = max(0.008, min(0.15, distance * 0.02))
        let far = max(25.0, distance * 16.0)
        return (near, far)
    }

    /// World-space camera position looking at `pivot`.
    public var cameraPosition: SIMD3<Float> {
        let back = orientation.act(SIMD3<Float>(0, 0, 1))
        return pivot + back * distance
    }

    /// Camera right, up, and forward unit vectors in world space.
    public var cameraBasis: (right: SIMD3<Float>, up: SIMD3<Float>, forward: SIMD3<Float>) {
        let r = orientation.act(SIMD3<Float>(1, 0, 0))
        let u = orientation.act(SIMD3<Float>(0, 1, 0))
        let f = orientation.act(SIMD3<Float>(0, 0, -1))
        return (r, u, f)
    }

    /// Exact 4x4 camera-to-world transform (model stays at identity scale = 1).
    public var cameraTransformMatrix: simd_float4x4 {
        let rot = simd_float4x4(orientation)
        var m = rot
        let pos = cameraPosition
        m.columns.3 = SIMD4<Float>(pos.x, pos.y, pos.z, 1.0)
        return m
    }

    /// Equivalent inverse transform applied to `terrainRoot` when rendering with a fixed origin camera.
    public var inverseSceneTransformMatrix: simd_float4x4 {
        cameraTransformMatrix.inverse
    }

    /// Casts a world-space ray through normalized screen coordinates `nx, ny` in `[-1, +1]` (0,0 = center).
    public func rayForNormalizedScreen(nx: Float, ny: Float, aspect: Float) -> (origin: SIMD3<Float>, direction: SIMD3<Float>) {
        let tanHalf = tan(fovYRadians * 0.5)
        let basis = cameraBasis
        let rightTerm: SIMD3<Float> = basis.right * (nx * tanHalf * max(aspect, 0.2))
        let upTerm: SIMD3<Float> = basis.up * (ny * tanHalf)
        let rawDir: SIMD3<Float> = basis.forward + rightTerm + upTerm
        let dir = simd_normalize(rawDir)
        return (cameraPosition, dir)
    }

    /// Projects a camera-centered 3D point (i.e. `localPoint - meshCenterOffset`) to screen coordinates
    /// matching `rayForNormalizedScreen`, RealityKit's `PerspectiveCamera`, and MetalSplatter's projection.
    public func projectToScreen(point: SIMD3<Float>, viewportSize: CGSize) -> CGPoint? {
        guard viewportSize.width > 1, viewportSize.height > 1 else { return nil }
        let camH = inverseSceneTransformMatrix * SIMD4<Float>(point.x, point.y, point.z, 1.0)
        let z = -camH.z
        guard z > dynamicClipPlanes.near * 0.5 else { return nil }
        let tanHalf = tan(fovYRadians * 0.5)
        let aspect = max(Float(viewportSize.width / viewportSize.height), 0.2)
        let nx = camH.x / (z * tanHalf * aspect)
        let ny = camH.y / (z * tanHalf)
        guard nx.isFinite, ny.isFinite else { return nil }
        let sx = CGFloat((nx + 1.0) * 0.5) * viewportSize.width
        let sy = CGFloat((1.0 - ny) * 0.5) * viewportSize.height
        return CGPoint(x: sx, y: sy)
    }

    /// Called at `.began` of single-finger orbit: cancels inertia and snaps `pivot` depth onto the 3D surface
    /// at screen center while preserving exact camera position & orientation (zero jump).
    public func snapPivotDepthToSurface(bvh: MeshBVH?, aspect: Float) {
        inertiaVelocity = .zero
        guard let bvh else { return }
        let ray = rayForNormalizedScreen(nx: 0, ny: 0, aspect: aspect)
        if let hit = bvh.raycast(origin: ray.origin, direction: ray.direction, maxDistance: max(20.0, distance * 4.0)) {
            pivot = hit.position
            distance = simd_clamp(hit.distance, max(0.05, modelRadius * 0.12), modelRadius * 5.0)
        }
    }

    /// Incremental Arcball/Turntable blended quaternion orbit around `pivot`:
    /// blends yaw axis between world-Y (turntable stability) and camera-local-up (pole freedom).
    public func orbit(deltaX: Float, deltaY: Float) {
        let sensitivity: Float = 0.0068
        let basis = cameraBasis
        let worldUp = SIMD3<Float>(0, 1, 0)
        // Smooth blend weight: 1.0 near horizon (turntable), smoothly shifts toward local up near top/bottom poles
        let poleBlend = simd_clamp(abs(simd_dot(basis.up, worldUp)), 0.0, 1.0)
        let signedWorldUp = simd_dot(basis.up, worldUp) >= 0 ? worldUp : -worldUp
        let rawYawAxis = signedWorldUp * poleBlend + basis.up * (1.0 - poleBlend)
        let yawAxis = simd_length(rawYawAxis) > 1e-5 ? simd_normalize(rawYawAxis) : basis.up

        let yawQuat = simd_quatf(angle: -deltaX * sensitivity, axis: yawAxis)
        let pitchQuat = simd_quatf(angle: -deltaY * sensitivity, axis: basis.right)
        orientation = simd_normalize(yawQuat * pitchQuat * orientation)
    }

    /// Records gesture release velocity (px/sec) to drive smooth post-release orbit inertia.
    public func endOrbit(velocityX: Float, velocityY: Float) {
        let maxSpeed: Float = 2400.0
        let v = SIMD2<Float>(velocityX, velocityY)
        let speed = simd_length(v)
        if speed < 40.0 {
            inertiaVelocity = .zero
        } else {
            inertiaVelocity = speed > maxSpeed ? (v * (maxSpeed / speed)) : v
        }
    }

    public func cancelInertia() {
        inertiaVelocity = .zero
    }

    /// Advances inertia damping by `dt` seconds. Returns `true` while inertia is still active.
    @discardableResult
    public func stepInertia(dt: Float) -> Bool {
        let speed = simd_length(inertiaVelocity)
        guard speed > 2.0, dt > 0, dt < 0.25 else {
            inertiaVelocity = .zero
            return false
        }
        orbit(deltaX: inertiaVelocity.x * dt, deltaY: inertiaVelocity.y * dt)
        let decay = exp(-7.5 * dt)
        inertiaVelocity *= decay
        if simd_length(inertiaVelocity) <= 2.0 {
            inertiaVelocity = .zero
            return false
        }
        return true
    }

    /// Two-finger pan along camera right/up vectors, proportional to `distance`, clamped inside safe sphere.
    public func pan(deltaX: Float, deltaY: Float, viewportHeight: Float) {
        inertiaVelocity = .zero
        let worldPerPx = (2.0 * distance * tan(fovYRadians * 0.5)) / max(viewportHeight, 1.0)
        let basis = cameraBasis
        pivot -= basis.right * (deltaX * worldPerPx)
        pivot += basis.up * (deltaY * worldPerPx)
        clampPivot()
    }

    /// Two-finger focal-point pinch zoom: keeps the world point under the fingers anchored on screen.
    public func zoom(scaleFactor: Float, focalNX: Float, focalNY: Float, aspect: Float) {
        inertiaVelocity = .zero
        let clamped = simd_clamp(scaleFactor, 0.72, 1.38)
        let oldDist = distance
        let newDist = simd_clamp(oldDist / clamped, max(0.05, modelRadius * 0.12), modelRadius * 5.0)
        let deltaDist = oldDist - newDist

        let tanHalf = tan(fovYRadians * 0.5)
        let basis = cameraBasis
        let safeAspect = max(aspect, 0.2)
        let focalOffset = basis.right * (focalNX * tanHalf * safeAspect) + basis.up * (focalNY * tanHalf)
        pivot += focalOffset * deltaDist
        distance = newDist
        clampPivot()
    }

    public func focus(on worldPoint: SIMD3<Float>) {
        inertiaVelocity = .zero
        pivot = worldPoint
        clampPivot()
    }

    private func clampPivot() {
        let delta = pivot - modelCenter
        let maxOffset = modelRadius * 1.35
        let len = simd_length(delta)
        if len > maxOffset && len > 1e-6 {
            pivot = modelCenter + (delta / len) * maxOffset
        }
    }
}

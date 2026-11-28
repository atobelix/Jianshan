import Foundation
import simd
import SpatialFusionCore

/// Surface-snapping orbit camera controller (RFC v2.0 §5.5.1, Review Item H):
/// - Keeps the 3D model fixed at scale = 1 (zero scale pollution on raycasts/measurements).
/// - Uses quaternion incremental rotation (allows smooth over-the-top inspection without gimbal lock).
/// - On `.began` of single-finger orbit, snaps `pivot` depth directly onto the 3D mesh surface at screen center
///   using `MeshBVH` so rotation always pivots naturally around the inspected object.
/// - Dynamic `near` / `far` clipping planes prevent near-plane clipping when zooming into keyboard details.
public final class OrbitCameraController {
    public private(set) var pivot: SIMD3<Float> = .zero
    public private(set) var distance: Float = 1.8
    public private(set) var orientation: simd_quatf = simd_quatf(angle: 0.38, axis: SIMD3<Float>(1, 0, 0))
    public private(set) var modelRadius: Float = 1.0
    public private(set) var modelCenter: SIMD3<Float> = .zero
    public var fovYRadians: Float = 55.0 * .pi / 180.0

    public init() {}

    /// Fits camera cleanly around a newly loaded mesh bounding box.
    public func fit(center: SIMD3<Float>, radius: Float) {
        self.modelCenter = center
        self.modelRadius = max(0.15, radius)
        self.pivot = center
        self.distance = max(0.35, self.modelRadius * 2.15)
        self.orientation = simd_quatf(angle: -0.35, axis: SIMD3<Float>(1, 0, 0))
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

    /// Called at `.began` of single-finger orbit: snaps `pivot` depth onto the 3D surface at screen center
    /// while preserving exact camera position & orientation (zero jump).
    public func snapPivotDepthToSurface(bvh: MeshBVH?, aspect: Float) {
        guard let bvh else { return }
        let ray = rayForNormalizedScreen(nx: 0, ny: 0, aspect: aspect)
        if let hit = bvh.raycast(origin: ray.origin, direction: ray.direction, maxDistance: max(20.0, distance * 4.0)) {
            pivot = hit.position
            distance = simd_clamp(hit.distance, max(0.05, modelRadius * 0.12), modelRadius * 5.0)
        }
    }

    /// Incremental quaternion orbit around `pivot` (allows smooth over-the-top inspection).
    public func orbit(deltaX: Float, deltaY: Float) {
        let sensitivity: Float = 0.0068
        let yawQuat = simd_quatf(angle: -deltaX * sensitivity, axis: SIMD3<Float>(0, 1, 0))
        let rightAxis = orientation.act(SIMD3<Float>(1, 0, 0))
        let pitchQuat = simd_quatf(angle: -deltaY * sensitivity, axis: rightAxis)
        orientation = simd_normalize(yawQuat * pitchQuat * orientation)
    }

    /// Two-finger pan along camera right/up vectors, proportional to `distance`, clamped inside safe sphere.
    public func pan(deltaX: Float, deltaY: Float, viewportHeight: Float) {
        let worldPerPx = (2.0 * distance * tan(fovYRadians * 0.5)) / max(viewportHeight, 1.0)
        let basis = cameraBasis
        pivot -= basis.right * (deltaX * worldPerPx)
        pivot += basis.up * (deltaY * worldPerPx)
        clampPivot()
    }

    /// Two-finger focal-point pinch zoom: keeps the world point under the fingers anchored on screen.
    public func zoom(scaleFactor: Float, focalNX: Float, focalNY: Float, aspect: Float) {
        let clamped = simd_clamp(scaleFactor, 0.72, 1.38)
        let oldDist = distance
        let newDist = simd_clamp(oldDist / clamped, max(0.05, modelRadius * 0.12), modelRadius * 5.0)
        let deltaDist = oldDist - newDist

        let tanHalf = tan(fovYRadians * 0.5)
        let basis = cameraBasis
        let focalOffset = basis.right * (focalNX * tanHalf * aspect) + basis.up * (focalNY * tanHalf)
        pivot += focalOffset * deltaDist
        distance = newDist
        clampPivot()
    }

    public func focus(on worldPoint: SIMD3<Float>) {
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

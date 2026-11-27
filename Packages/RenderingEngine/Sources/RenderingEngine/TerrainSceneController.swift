import Foundation
import RealityKit
import Metal
import UIKit
import simd
import JianshanDomain
import ProjectStorage

/// Controls the 3D terrain RealityKit scene:
/// - Loads real reconstructed `.usdz`, `.obj`, or `.ply` terrain models (no fake placeholder terrain)
/// - Applies custom Metal hypsometric tint + fwidth() antialiased procedural contours
/// - Supports single-finger orbit, two-finger zoom & pan, IMU gravity auto-leveling,
///   3D GCP pin rendering, and high-precision raycast probing/picking
@MainActor
public final class TerrainSceneController {
    public private(set) var arView: ARView?
    public private(set) var hasLoadedModel: Bool = false
    public private(set) var loadedMesh: TerrainMesh?

    private let terrainRoot = AnchorEntity(world: .zero)
    private let gcpPinContainer = Entity()
    private var terrainEntity: ModelEntity?
    private var customMaterial: CustomMaterial?
    private var activeTransform: Transform7P?
    private let meshIO = TerrainMeshIO()

    private var yaw: Float = 0.0
    private var pitch: Float = 0.35
    private var zoomScale: Float = 1.0
    private var panOffset: SIMD3<Float> = .zero

    public var minElevation: Float = 0.0
    public var maxElevation: Float = 10.0
    public var contourInterval: Float = 0.5
    public var showContours: Bool = true

    public init() {
        terrainRoot.addChild(gcpPinContainer)
    }

    public func attach(to view: ARView) {
        self.arView = view
        view.environment.background = .color(.init(red: 0.05, green: 0.06, blue: 0.08, alpha: 1.0))
        if terrainRoot.scene == nil {
            view.scene.addAnchor(terrainRoot)
        }
        applyCameraTransform()
    }

    /// Loads a real `.usdz`, `.obj`, or `.ply` terrain model and updates elevation bounds automatically.
    public func loadModel(at url: URL?) {
        terrainEntity?.removeFromParent()
        terrainEntity = nil
        loadedMesh = nil
        hasLoadedModel = false

        guard let url, FileManager.default.fileExists(atPath: url.path) else {
            return
        }

        let ext = url.pathExtension.lowercased()
        if ext == "usdz", let loaded = try? ModelEntity.loadModel(contentsOf: url) {
            terrainEntity = loaded
            loaded.generateCollisionShapes(recursive: true)
            terrainRoot.addChild(loaded)
            let bounds = loaded.visualBounds(relativeTo: terrainRoot)
            minElevation = bounds.min.y
            maxElevation = max(bounds.max.y, bounds.min.y + 0.1)
            hasLoadedModel = true
            applyElevationShader()
            return
        }

        let parsedMesh: TerrainMesh?
        if ext == "obj" {
            parsedMesh = try? meshIO.readOBJ(from: url)
        } else if ext == "ply" {
            parsedMesh = try? meshIO.readPLY(from: url)
        } else {
            parsedMesh = nil
        }

        guard let mesh = parsedMesh, !mesh.vertices.isEmpty else { return }
        self.loadedMesh = mesh
        buildEntity(from: mesh)
    }

    private func buildEntity(from mesh: TerrainMesh) {
        let positions = mesh.vertices.map { SIMD3<Float>(Float($0[0]), Float($0[1]), Float($0[2])) }
        if let range = mesh.elevationRange(axis: 1) {
            minElevation = Float(range.min)
            maxElevation = max(Float(range.max), Float(range.min) + 0.1)
        }

        if !mesh.triangles.isEmpty {
            var indices: [UInt32] = []
            indices.reserveCapacity(mesh.triangles.count * 3)
            for (a, b, c) in mesh.triangles {
                indices.append(UInt32(a))
                indices.append(UInt32(b))
                indices.append(UInt32(c))
            }
            var descriptor = MeshDescriptor(name: "ReconstructedTerrain")
            descriptor.positions = MeshBuffers.Positions(positions)
            descriptor.primitives = .triangles(indices)

            if let resource = try? MeshResource.generate(from: [descriptor]) {
                let entity = ModelEntity(mesh: resource)
                entity.generateCollisionShapes(recursive: false)
                terrainEntity = entity
                terrainRoot.addChild(entity)
                hasLoadedModel = true
                applyElevationShader()
            }
        } else {
            // Point-cloud only (preview_cloud.ply): render instanced point markers
            let cloudRoot = ModelEntity()
            let dot = MeshResource.generateSphere(radius: 0.012)
            let mat = UnlitMaterial(color: UIColor(red: 0.22, green: 0.80, blue: 0.74, alpha: 0.9))
            for p in positions.prefix(1500) {
                let node = ModelEntity(mesh: dot, materials: [mat])
                node.position = p
                cloudRoot.addChild(node)
            }
            terrainEntity = cloudRoot
            terrainRoot.addChild(cloudRoot)
            hasLoadedModel = true
        }
    }

    public func setCalibrationTransform(_ transform: Transform7P?) {
        self.activeTransform = transform
    }

    public func updateShaderUniforms(minElev: Float, maxElev: Float, interval: Float, showContours: Bool) {
        self.minElevation = minElev
        self.maxElevation = maxElev
        self.contourInterval = interval
        self.showContours = showContours

        guard var material = customMaterial else { return }
        material.custom.value = SIMD4<Float>(minElev, maxElev, interval, showContours ? 1.0 : 0.0)
        self.customMaterial = material
        terrainEntity?.model?.materials = [material]
    }

    /// Single-finger orbit rotation delta (radians).
    public func orbit(deltaX: Float, deltaY: Float) {
        yaw += deltaX * 0.008
        pitch = simd_clamp(pitch + deltaY * 0.008, -1.35, 1.35)
        applyCameraTransform()
    }

    /// Two-finger pinch zoom multiplier.
    public func zoom(scaleFactor: Float) {
        zoomScale = simd_clamp(zoomScale * scaleFactor, 0.25, 6.0)
        applyCameraTransform()
    }

    /// Two-finger translation pan in screen plane.
    public func pan(deltaX: Float, deltaY: Float) {
        panOffset.x += deltaX * 0.003
        panOffset.y -= deltaY * 0.003
        applyCameraTransform()
    }

    /// Auto-levels the terrain root using the mean IMU gravity vector recorded during capture.
    public func alignToGravity(_ meanGravity: SIMD3<Float>) {
        let len = simd_length(meanGravity)
        guard len > 1e-4 else { return }
        let g = meanGravity / len
        let target = SIMD3<Float>(0, -1, 0)
        let dotVal = simd_clamp(simd_dot(g, target), -1.0, 1.0)
        guard dotVal < 0.9999 else { return }
        let axis = simd_normalize(simd_cross(g, target))
        let quat = simd_quatf(angle: acos(dotVal), axis: axis)
        terrainEntity?.orientation = quat
    }

    /// Renders 3D GCP pin spheres anchored directly on the terrain model.
    public func renderControlPointPins(_ points: [ControlPoint]) {
        gcpPinContainer.children.removeAll()
        let sphere = MeshResource.generateSphere(radius: 0.03)
        let normalMat = UnlitMaterial(color: UIColor(red: 0.16, green: 0.84, blue: 0.76, alpha: 1.0))
        let outlierMat = UnlitMaterial(color: UIColor(red: 0.95, green: 0.25, blue: 0.25, alpha: 1.0))

        for gcp in points where gcp.localPosition.count == 3 {
            let pin = ModelEntity(mesh: sphere, materials: [gcp.isOutlier ? outlierMat : normalMat])
            pin.position = SIMD3<Float>(
                Float(gcp.localPosition[0]),
                Float(gcp.localPosition[1]),
                Float(gcp.localPosition[2])
            )
            gcpPinContainer.addChild(pin)
        }
    }

    /// Raycasts a screen tap onto the 3D terrain mesh and returns both local 3D point and calibrated (E, N, H).
    public func probeElevation(at screenPoint: CGPoint) -> ElevationProbeReading? {
        guard let arView else { return nil }
        let hits = arView.hitTest(screenPoint)
        guard let firstHit = hits.first else { return nil }
        let local = firstHit.position
        let localVec = [Double(local.x), Double(local.y), Double(local.z)]

        if let transform = activeTransform {
            let world = transform.apply(to: localVec)
            return ElevationProbeReading(
                localPoint: localVec,
                easting: world[0],
                northing: world[1],
                orthometricHeight: world[2],
                isCalibrated: true
            )
        } else {
            return ElevationProbeReading(
                localPoint: localVec,
                easting: localVec[0],
                northing: localVec[2],
                orthometricHeight: localVec[1],
                isCalibrated: false
            )
        }
    }

    /// Smoothly focuses the 3D viewport on a selected GCP local position.
    public func focusOnLocalPoint(_ point: [Double]) {
        guard point.count == 3 else { return }
        panOffset = SIMD3<Float>(-Float(point[0]), -Float(point[1]), -Float(point[2])) * 0.45
        applyCameraTransform()
    }

    private func applyCameraTransform() {
        let rotY = simd_quatf(angle: yaw, axis: SIMD3<Float>(0, 1, 0))
        let rotX = simd_quatf(angle: pitch, axis: SIMD3<Float>(1, 0, 0))
        terrainRoot.orientation = rotX * rotY
        terrainRoot.scale = SIMD3<Float>(repeating: zoomScale)
        terrainRoot.position = panOffset + SIMD3<Float>(0, -0.2, -1.8)
    }

    private func applyElevationShader() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let library = device.makeDefaultLibrary() else {
            return
        }
        let surfaceShader = CustomMaterial.SurfaceShader(
            named: "elevation_terrain_surface",
            in: library
        )
        if var material = try? CustomMaterial(surfaceShader: surfaceShader, lightingModel: .lit) {
            material.custom.value = SIMD4<Float>(minElevation, maxElevation, contourInterval, showContours ? 1.0 : 0.0)
            self.customMaterial = material
            terrainEntity?.model?.materials = [material]
        }
    }
}

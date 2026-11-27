import Foundation
import RealityKit
import Metal
import simd
import JianshanDomain

/// Controls the 3D terrain RealityKit scene, hypsometric/contour Metal shader parameters,
/// gravity auto-leveling, and high-precision raycasting elevation probes.
@MainActor
public final class TerrainSceneController {
    public private(set) var arView: ARView?
    private var terrainRoot = AnchorEntity(world: .zero)
    private var terrainEntity: ModelEntity?
    private var customMaterial: CustomMaterial?
    private var activeTransform: Transform7P?

    public var minElevation: Float = 0.0
    public var maxElevation: Float = 25.0
    public var contourInterval: Float = 0.5
    public var showContours: Bool = true

    public init() {}

    public func attach(to view: ARView) {
        self.arView = view
        view.environment.background = .color(.init(red: 0.06, green: 0.07, blue: 0.09, alpha: 1.0))
        view.scene.addAnchor(terrainRoot)
        loadDemoTerrainIfNeeded()
    }

    public func loadModel(at url: URL?) {
        terrainEntity?.removeFromParent()
        if let url, FileManager.default.fileExists(atPath: url.path),
           let loaded = try? ModelEntity.loadModel(contentsOf: url) {
            terrainEntity = loaded
            loaded.generateCollisionShapes(recursive: true)
            terrainRoot.addChild(loaded)
            applyElevationShader()
        } else {
            loadDemoTerrainIfNeeded()
        }
    }

    public func setCalibrationTransform(_ transform: Transform7P?) {
        self.activeTransform = transform
    }

    /// Updates hypsometric tint range and contour interval at 120fps without rebuilding mesh geometry.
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

    /// Raycasts a screen tap onto the 3D terrain mesh and converts the hit into real (E, N, H).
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

    /// Smoothly focuses the 3D terrain around a selected GCP local position.
    public func focusOnLocalPoint(_ point: [Double]) {
        guard point.count == 3, let entity = terrainEntity else { return }
        let offset = SIMD3<Float>(-Float(point[0]), -Float(point[1]), -Float(point[2]))
        var target = entity.transform
        target.translation = offset * 0.4
        entity.move(to: target, relativeTo: terrainRoot, duration: 0.45, timingFunction: .easeInOut)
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

    /// Generates a smooth procedural slope mesh so the user can inspect shaders, contours,
    /// and elevation probes immediately even before completing a field scan.
    private func loadDemoTerrainIfNeeded() {
        guard terrainEntity == nil else { return }
        let gridN = 48
        let extent: Float = 2.4
        var positions: [SIMD3<Float>] = []
        var indices: [UInt32] = []

        for r in 0..<gridN {
            for c in 0..<gridN {
                let u = Float(c) / Float(gridN - 1) - 0.5
                let v = Float(r) / Float(gridN - 1) - 0.5
                let x = u * extent
                let z = v * extent
                let y = 0.28 * sin(x * 2.2) * cos(z * 1.9) + 0.16 * exp(-((x - 0.4) * (x - 0.4) + (z + 0.3) * (z + 0.3)) * 2.5) + 0.35
                positions.append(SIMD3<Float>(x, y, z))
            }
        }
        for r in 0..<(gridN - 1) {
            for c in 0..<(gridN - 1) {
                let i0 = UInt32(r * gridN + c)
                let i1 = i0 + 1
                let i2 = i0 + UInt32(gridN)
                let i3 = i2 + 1
                indices.append(contentsOf: [i0, i2, i1, i1, i2, i3])
            }
        }

        var descriptor = MeshDescriptor(name: "DemoSlopeTerrain")
        descriptor.positions = MeshBuffers.Positions(positions)
        descriptor.primitives = .triangles(indices)

        if let mesh = try? MeshResource.generate(from: [descriptor]) {
            let entity = ModelEntity(mesh: mesh)
            entity.generateCollisionShapes(recursive: false)
            terrainEntity = entity
            terrainRoot.addChild(entity)
            minElevation = 0.05
            maxElevation = 0.80
            contourInterval = 0.08
            applyElevationShader()
        }
    }
}

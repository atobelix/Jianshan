import Foundation
import RealityKit
import Metal
import UIKit
import CoreGraphics
import simd
import JianshanDomain
import ProjectStorage

public enum TerrainRenderMode: String, CaseIterable, Identifiable, Sendable {
    case realColor = "真实影像"
    case hypsometric = "高程设色"

    public var id: String { rawValue }
}

/// Controls the 3D terrain RealityKit scene:
/// - Loads real reconstructed `.usdz`, `.obj`, or `.ply` terrain models
/// - Supports live iterative preview mesh updates during reconstruction
/// - Switches seamlessly between `.realColor` (photographic RGB TextureResource)
///   and `.hypsometric` (model-space locked Metal elevation shader + contours)
@MainActor
public final class TerrainSceneController {
    public private(set) var arView: ARView?
    public private(set) var hasLoadedModel: Bool = false
    public private(set) var loadedMesh: TerrainMesh?
    public private(set) var renderMode: TerrainRenderMode = .realColor

    private let terrainRoot = AnchorEntity(world: .zero)
    private let gcpPinContainer = Entity()
    private var terrainEntity: ModelEntity?
    private var realColorMaterial: RealityKit.Material?
    private var hypsometricMaterial: CustomMaterial?
    private var activeTransform: Transform7P?
    private let meshIO = TerrainMeshIO()

    private var yaw: Float = 0.0
    private var pitch: Float = 0.42
    private var zoomScale: Float = 1.0
    private var panOffset: SIMD3<Float> = .zero
    private var meshCenterOffset: SIMD3<Float> = .zero

    public var minElevation: Float = 0.0
    public var maxElevation: Float = 5.0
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

    public func loadModel(at url: URL?) {
        terrainEntity?.removeFromParent()
        terrainEntity = nil
        loadedMesh = nil
        hasLoadedModel = false
        realColorMaterial = nil

        guard let url, FileManager.default.fileExists(atPath: url.path) else {
            return
        }

        let ext = url.pathExtension.lowercased()
        if ext == "usdz", let loaded = try? ModelEntity.loadModel(contentsOf: url) {
            terrainEntity = loaded
            loaded.generateCollisionShapes(recursive: true)
            terrainRoot.addChild(loaded)
            let bounds = loaded.visualBounds(relativeTo: loaded)
            minElevation = bounds.min.y
            maxElevation = max(bounds.max.y, bounds.min.y + 0.1)
            realColorMaterial = loaded.model?.materials.first
            hasLoadedModel = true
            buildHypsometricMaterial()
            applyActiveMaterial()
            return
        }

        let parsedMesh: TerrainMesh?
        if ext == "ply" {
            parsedMesh = try? meshIO.readPLY(from: url)
        } else if ext == "obj" {
            parsedMesh = try? meshIO.readOBJ(from: url)
        } else {
            parsedMesh = nil
        }

        guard let mesh = parsedMesh, !mesh.vertices.isEmpty else { return }
        updatePreviewMesh(mesh)
    }

    /// Replaces the displayed 3D terrain mesh immediately (used both for initial load and live iterative refinement).
    public func updatePreviewMesh(_ mesh: TerrainMesh) {
        terrainEntity?.removeFromParent()
        self.loadedMesh = mesh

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

            if let gw = mesh.gridWidth, let gh = mesh.gridHeight, gw * gh == mesh.vertices.count {
                var uvs: [SIMD2<Float>] = []
                uvs.reserveCapacity(mesh.vertices.count)
                for r in 0..<gh {
                    let v = Float(r) / Float(max(1, gh - 1))
                    for c in 0..<gw {
                        let u = Float(c) / Float(max(1, gw - 1))
                        uvs.append(SIMD2<Float>(u, 1.0 - v))
                    }
                }
                descriptor.textureCoordinates = MeshBuffers.TextureCoordinates(uvs)
                if mesh.hasRGBColors, let tex = makeRGBTexture(colors: mesh.vertexColors, width: gw, height: gh) {
                    var pbr = PhysicallyBasedMaterial()
                    pbr.baseColor = .init(texture: .init(tex))
                    pbr.roughness = 0.85
                    pbr.metallic = 0.0
                    pbr.faceCulling = .none
                    self.realColorMaterial = pbr
                }
            }

            if self.realColorMaterial == nil {
                var fallback = PhysicallyBasedMaterial()
                fallback.baseColor = .init(tint: UIColor(red: 0.52, green: 0.55, blue: 0.53, alpha: 1.0))
                fallback.roughness = 0.85
                fallback.faceCulling = .none
                self.realColorMaterial = fallback
            }

            if let resource = try? MeshResource.generate(from: [descriptor]) {
                let entity = ModelEntity(mesh: resource)
                entity.generateCollisionShapes(recursive: false)
                // Auto-center terrain around its bounding box center & auto-fit scale on screen
                let bounds = entity.visualBounds(relativeTo: entity)
                self.meshCenterOffset = bounds.center
                entity.position = -bounds.center
                let extent = max(bounds.extents.x, max(bounds.extents.z, 0.2))
                self.zoomScale = simd_clamp(1.35 / extent, 0.25, 4.0)
                terrainEntity = entity
                terrainRoot.addChild(entity)
                hasLoadedModel = true
                buildHypsometricMaterial()
                applyActiveMaterial()
                applyCameraTransform()
            }
        } else {
            let cloudRoot = ModelEntity()
            let dot = MeshResource.generateSphere(radius: 0.012)
            let defaultMat = UnlitMaterial(color: UIColor(red: 0.22, green: 0.80, blue: 0.74, alpha: 0.9))
            let hasRGB = mesh.hasRGBColors
            for (idx, p) in positions.prefix(1200).enumerated() {
                let mat: UnlitMaterial
                if hasRGB {
                    let c = mesh.vertexColors[idx]
                    mat = UnlitMaterial(color: UIColor(
                        red: CGFloat(c[0]) / 255.0,
                        green: CGFloat(c[1]) / 255.0,
                        blue: CGFloat(c[2]) / 255.0,
                        alpha: 0.95
                    ))
                } else {
                    mat = defaultMat
                }
                let node = ModelEntity(mesh: dot, materials: [mat])
                node.position = p
                cloudRoot.addChild(node)
            }
            terrainEntity = cloudRoot
            terrainRoot.addChild(cloudRoot)
            hasLoadedModel = true
        }
    }

    public func setRenderMode(_ mode: TerrainRenderMode) {
        self.renderMode = mode
        applyActiveMaterial()
    }

    public func setCalibrationTransform(_ transform: Transform7P?) {
        self.activeTransform = transform
    }

    public func updateShaderUniforms(minElev: Float, maxElev: Float, interval: Float, showContours: Bool) {
        self.minElevation = minElev
        self.maxElevation = maxElev
        self.contourInterval = interval
        self.showContours = showContours

        if var mat = hypsometricMaterial {
            mat.custom.value = SIMD4<Float>(minElev, maxElev, interval, showContours ? 1.0 : 0.0)
            self.hypsometricMaterial = mat
        }
        applyActiveMaterial()
    }

    public func orbit(deltaX: Float, deltaY: Float) {
        yaw += deltaX * 0.008
        pitch = simd_clamp(pitch + deltaY * 0.008, -1.35, 1.35)
        applyCameraTransform()
    }

    public func zoom(scaleFactor: Float) {
        zoomScale = simd_clamp(zoomScale * scaleFactor, 0.25, 6.0)
        applyCameraTransform()
    }

    public func pan(deltaX: Float, deltaY: Float) {
        panOffset.x += deltaX * 0.003
        panOffset.y -= deltaY * 0.003
        applyCameraTransform()
    }

    public func renderControlPointPins(_ points: [ControlPoint]) {
        gcpPinContainer.children.removeAll()
        let sphere = MeshResource.generateSphere(radius: 0.028)
        let normalMat = UnlitMaterial(color: UIColor(red: 0.16, green: 0.84, blue: 0.76, alpha: 1.0))
        let outlierMat = UnlitMaterial(color: UIColor(red: 0.95, green: 0.25, blue: 0.25, alpha: 1.0))

        for gcp in points where gcp.localPosition.count == 3 {
            let pin = ModelEntity(mesh: sphere, materials: [gcp.isOutlier ? outlierMat : normalMat])
            pin.position = SIMD3<Float>(
                Float(gcp.localPosition[0]),
                Float(gcp.localPosition[1]),
                Float(gcp.localPosition[2])
            ) - meshCenterOffset
            gcpPinContainer.addChild(pin)
        }
    }

    public func probeElevation(at screenPoint: CGPoint) -> ElevationProbeReading? {
        guard let arView else { return nil }
        let hits = arView.hitTest(screenPoint)
        guard let firstHit = hits.first else { return nil }
        let local = terrainEntity?.convert(position: firstHit.position, from: nil) ?? firstHit.position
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

    private func buildHypsometricMaterial() {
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
            material.faceCulling = .none
            self.hypsometricMaterial = material
        }
    }

    private func applyActiveMaterial() {
        guard let entity = terrainEntity, entity.model != nil else { return }
        switch renderMode {
        case .realColor:
            if let realColorMaterial {
                entity.model?.materials = [realColorMaterial]
            }
        case .hypsometric:
            if let hypsometricMaterial {
                entity.model?.materials = [hypsometricMaterial]
            }
        }
    }

    private func makeRGBTexture(colors: [[UInt8]], width: Int, height: Int) -> TextureResource? {
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for i in 0..<(width * height) {
            let c = colors[i]
            rgba[i * 4] = c[0]
            rgba[i * 4 + 1] = c[1]
            rgba[i * 4 + 2] = c[2]
            rgba[i * 4 + 3] = 255
        }
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let cgImage = CGImage(
                width: width,
                height: height,
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: width * 4,
                space: colorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: true,
                intent: .defaultIntent
              ) else {
            return nil
        }
        return try? TextureResource.generate(from: cgImage, options: .init(semantic: .color))
    }
}

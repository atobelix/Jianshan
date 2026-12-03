import Foundation
import RealityKit
import Metal
import UIKit
import CoreGraphics
import simd
import JianshanDomain
import ProjectStorage
import SpatialFusionCore

public enum TerrainRenderMode: String, CaseIterable, Identifiable, Sendable {
    case realColor = "真实空间"
    case hypsometric = "高程设色"

    public var id: String { rawValue }
}

/// Controls the 3D RealityKit spatial viewport & shared `OrbitCameraController` + `MeshBVH`:
/// - Explicit `PerspectiveCamera` locked to `orbitCamera.fovYRadians` (55°) and `dynamicClipPlanes`
///   so screen-space raycasts align 100% with rendered pixels.
/// - Exact Möller–Trumbore `MeshBVH` raycast in unscaled local ARKit metric coordinates.
@MainActor
public final class TerrainSceneController {
    public private(set) var arView: ARView?
    public private(set) var hasLoadedModel: Bool = false
    public private(set) var loadedMesh: TerrainMesh?
    public private(set) var renderMode: TerrainRenderMode = .realColor
    public private(set) var meshCenterOffset: SIMD3<Float> = .zero
    public private(set) var activeViewportSize: CGSize = CGSize(width: 390, height: 844)

    public let orbitCamera = OrbitCameraController()
    public var onCameraChanged: (@MainActor () -> Void)?

    private let cameraAnchor = AnchorEntity(world: .zero)
    private let perspectiveCamera = PerspectiveCamera()
    private let terrainRoot = AnchorEntity(world: .zero)
    private let gcpPinContainer = Entity()
    private let trajectoryContainer = Entity()
    private let measureContainer = Entity()
    private var terrainEntity: ModelEntity?
    private var realColorMaterial: RealityKit.Material?
    private var hypsometricMaterial: CustomMaterial?
    private var activeTransform: Transform7P?
    private let meshIO = TerrainMeshIO()

    private var inertiaDisplayLink: CADisplayLink?
    private var inertiaProxy: DisplayLinkProxy?
    private var lastInertiaTimestamp: CFTimeInterval = 0
    private var meshBVH: MeshBVH?
    private var hasInitializedCameraFit = false

    public var minElevation: Float = 0.0
    public var maxElevation: Float = 5.0
    public var contourInterval: Float = 0.5
    public var showContours: Bool = true

    public init() {
        perspectiveCamera.camera.fieldOfViewInDegrees = orbitCamera.fovYRadians * 180.0 / .pi
        cameraAnchor.addChild(perspectiveCamera)
        terrainRoot.addChild(gcpPinContainer)
        terrainRoot.addChild(trajectoryContainer)
        terrainRoot.addChild(measureContainer)
    }

    public func updateViewportSize(_ size: CGSize) {
        guard size.width > 1, size.height > 1 else { return }
        activeViewportSize = size
    }

    public func projectionSnapshot() -> ViewportProjectionSnapshot {
        ViewportProjectionSnapshot(
            inverseViewMatrix: orbitCamera.inverseSceneTransformMatrix,
            fovYRadians: orbitCamera.fovYRadians,
            nearPlane: orbitCamera.dynamicClipPlanes.near,
            centerOffset: meshCenterOffset
        )
    }

    public func projectLocalPointToScreen(_ localPoint: [Double], in viewportSize: CGSize? = nil) -> CGPoint? {
        projectionSnapshot().projectLocalPoint(localPoint, in: viewportSize ?? activeViewportSize)
    }

    public func attach(to view: ARView) {
        self.arView = view
        if view.bounds.width > 1, view.bounds.height > 1 {
            activeViewportSize = view.bounds.size
        }
        view.environment.background = .color(.init(red: 0.05, green: 0.06, blue: 0.08, alpha: 1.0))
        if cameraAnchor.scene == nil {
            view.scene.addAnchor(cameraAnchor)
        }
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
        hasInitializedCameraFit = false

        guard let url, FileManager.default.fileExists(atPath: url.path) else {
            return
        }

        let ext = url.pathExtension.lowercased()
        if ext == "usdz", let loaded = try? ModelEntity.loadModel(contentsOf: url) {
            terrainEntity = loaded
            loaded.generateCollisionShapes(recursive: true)
            let bounds = loaded.visualBounds(relativeTo: loaded)
            self.meshCenterOffset = bounds.center
            loaded.position = -bounds.center
            terrainRoot.addChild(loaded)
            minElevation = bounds.min.y
            maxElevation = max(bounds.max.y, bounds.min.y + 0.1)
            realColorMaterial = loaded.model?.materials.first
            hasLoadedModel = true
            buildHypsometricMaterial()
            applyActiveMaterial()
            applyCameraTransform()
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
        let dir = url.deletingLastPathComponent()
        let texURL = dir.appendingPathComponent("model_texture.png")
        let uvURL = dir.appendingPathComponent("model_uv.bin")
        let hasBakedTex = FileManager.default.fileExists(atPath: texURL.path) && FileManager.default.fileExists(atPath: uvURL.path)
        updatePreviewMesh(
            mesh,
            resetCameraFit: true,
            bakedTextureURL: hasBakedTex ? texURL : nil,
            bakedUVURL: hasBakedTex ? uvURL : nil
        )
    }

    /// Replaces the displayed 3D space mesh or batched surfel cloud immediately.
    public func updatePreviewMesh(
        _ mesh: TerrainMesh,
        resetCameraFit: Bool = false,
        bakedTextureURL: URL? = nil,
        bakedUVURL: URL? = nil
    ) {
        terrainEntity?.removeFromParent()
        self.loadedMesh = mesh
        self.realColorMaterial = nil

        if let range = mesh.elevationRange(axis: 1) {
            minElevation = Float(range.min)
            maxElevation = max(Float(range.max), Float(range.min) + 0.1)
        }

        let entity: ModelEntity?
        if !mesh.triangles.isEmpty {
            entity = makeArbitrary3DMeshEntity(from: mesh, bakedTextureURL: bakedTextureURL, bakedUVURL: bakedUVURL)
        } else {
            entity = makeBatchedSurfelCloudEntity(from: mesh)
        }

        guard let entity else { return }
        let bounds = entity.visualBounds(relativeTo: entity)
        if !mesh.triangles.isEmpty {
            self.meshBVH = MeshBVH(mesh: mesh)
        } else {
            self.meshBVH = nil
        }
        if !hasInitializedCameraFit || resetCameraFit {
            self.meshCenterOffset = bounds.center
            let radius = max(0.20, simd_length(bounds.extents) * 0.5)
            orbitCamera.fit(center: .zero, radius: radius)
            self.hasInitializedCameraFit = true
        }
        entity.position = -meshCenterOffset
        terrainEntity = entity
        terrainRoot.addChild(entity)
        hasLoadedModel = true
        buildHypsometricMaterial()
        applyActiveMaterial()
        applyCameraTransform()
    }

    /// Fits camera framing when a 3DGS asset loads without an accompanying mesh yet.
    public func fitExternalBoundsIfNeeded(center: SIMD3<Float>, radius: Float) {
        guard !hasInitializedCameraFit else { return }
        self.meshCenterOffset = center
        orbitCamera.fit(center: .zero, radius: max(0.20, radius))
        self.hasInitializedCameraFit = true
        applyCameraTransform()
    }

    private func makeArbitrary3DMeshEntity(
        from mesh: TerrainMesh,
        bakedTextureURL: URL? = nil,
        bakedUVURL: URL? = nil
    ) -> ModelEntity? {
        let triCount = mesh.triangles.count
        guard triCount > 0 else { return nil }
        let hasRGB = mesh.hasRGBColors

        var bakedUVs: [Float]?
        var bakedTexResource: TextureResource?
        if let texURL = bakedTextureURL, let uvURL = bakedUVURL,
           let uvData = try? Data(contentsOf: uvURL),
           uvData.count == triCount * 6 * MemoryLayout<Float>.stride,
           let tex = try? TextureResource.load(contentsOf: texURL) {
            bakedUVs = uvData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            bakedTexResource = tex
        }

        var positions: [SIMD3<Float>] = []
        var uvs: [SIMD2<Float>] = []
        var indices: [UInt32] = []
        positions.reserveCapacity(triCount * 3)
        uvs.reserveCapacity(triCount * 3)
        indices.reserveCapacity(triCount * 6)

        let useBaked = (bakedUVs != nil && bakedTexResource != nil)
        let atlasSide = useBaked ? 2 : max(2, Int(ceil(sqrt(Double(triCount)))))
        var atlasColors = useBaked ? [] : [[UInt8]](repeating: [150, 154, 150], count: atlasSide * atlasSide)

        for (tIdx, tri) in mesh.triangles.enumerated() {
            guard tri.0 < mesh.vertices.count, tri.1 < mesh.vertices.count, tri.2 < mesh.vertices.count else { continue }
            let v0 = mesh.vertices[tri.0], v1 = mesh.vertices[tri.1], v2 = mesh.vertices[tri.2]
            let base = UInt32(positions.count)
            positions.append(SIMD3<Float>(Float(v0[0]), Float(v0[1]), Float(v0[2])))
            positions.append(SIMD3<Float>(Float(v1[0]), Float(v1[1]), Float(v1[2])))
            positions.append(SIMD3<Float>(Float(v2[0]), Float(v2[1]), Float(v2[2])))
            indices.append(contentsOf: [base, base + 1, base + 2, base, base + 2, base + 1])

            if let bUV = bakedUVs {
                let off = tIdx * 6
                uvs.append(SIMD2<Float>(bUV[off], bUV[off + 1]))
                uvs.append(SIMD2<Float>(bUV[off + 2], bUV[off + 3]))
                uvs.append(SIMD2<Float>(bUV[off + 4], bUV[off + 5]))
            } else {
                let col = tIdx % atlasSide, row = tIdx / atlasSide
                let uv = SIMD2<Float>((Float(col) + 0.5) / Float(atlasSide), 1.0 - (Float(row) + 0.5) / Float(atlasSide))
                uvs.append(contentsOf: [uv, uv, uv])
                if hasRGB {
                    let c0 = mesh.vertexColors[tri.0], c1 = mesh.vertexColors[tri.1], c2 = mesh.vertexColors[tri.2]
                    atlasColors[row * atlasSide + col] = [
                        UInt8((Int(c0[0]) + Int(c1[0]) + Int(c2[0])) / 3),
                        UInt8((Int(c0[1]) + Int(c1[1]) + Int(c2[1])) / 3),
                        UInt8((Int(c0[2]) + Int(c1[2]) + Int(c2[2])) / 3)
                    ]
                }
            }
        }

        var descriptor = MeshDescriptor(name: "Spatial3DMesh")
        descriptor.positions = MeshBuffers.Positions(positions)
        descriptor.textureCoordinates = MeshBuffers.TextureCoordinates(uvs)
        descriptor.primitives = .triangles(indices)

        if let photoTex = bakedTexResource {
            var mat = UnlitMaterial()
            mat.color = .init(texture: .init(photoTex))
            self.realColorMaterial = mat
        } else if let tex = makeRGBTexture(colors: atlasColors, width: atlasSide, height: atlasSide) {
            var pbr = PhysicallyBasedMaterial()
            pbr.baseColor = .init(texture: .init(tex))
            pbr.roughness = 0.85
            pbr.metallic = 0.0
            pbr.faceCulling = .none
            self.realColorMaterial = pbr
        }

        guard let resource = try? MeshResource.generate(from: [descriptor]) else { return nil }
        let entity = ModelEntity(mesh: resource)
        entity.generateCollisionShapes(recursive: false)
        return entity
    }

    private func makeBatchedSurfelCloudEntity(from mesh: TerrainMesh) -> ModelEntity? {
        let count = min(mesh.vertices.count, 5000)
        guard count > 0 else { return nil }
        let hasRGB = mesh.hasRGBColors
        let halfSize: Float = 0.014

        var positions: [SIMD3<Float>] = []
        var uvs: [SIMD2<Float>] = []
        var indices: [UInt32] = []
        positions.reserveCapacity(count * 4)
        uvs.reserveCapacity(count * 4)
        indices.reserveCapacity(count * 6)

        let atlasSide = max(2, Int(ceil(sqrt(Double(count)))))
        var atlasColors = [[UInt8]](repeating: [150, 154, 150], count: atlasSide * atlasSide)

        for i in 0..<count {
            let v = mesh.vertices[i]
            let p = SIMD3<Float>(Float(v[0]), Float(v[1]), Float(v[2]))
            let planes: [(SIMD3<Float>, SIMD3<Float>)] = [
                (SIMD3<Float>(halfSize, 0, 0), SIMD3<Float>(0, halfSize, 0)),
                (SIMD3<Float>(halfSize, 0, 0), SIMD3<Float>(0, 0, halfSize)),
                (SIMD3<Float>(0, halfSize, 0), SIMD3<Float>(0, 0, halfSize))
            ]
            let col = i % atlasSide
            let row = i / atlasSide
            let uv = SIMD2<Float>((Float(col) + 0.5) / Float(atlasSide), 1.0 - (Float(row) + 0.5) / Float(atlasSide))
            if hasRGB {
                atlasColors[row * atlasSide + col] = mesh.vertexColors[i]
            }
            for (ax, ay) in planes {
                let base = UInt32(positions.count)
                positions.append(p - ax - ay)
                positions.append(p + ax - ay)
                positions.append(p + ax + ay)
                positions.append(p - ax + ay)
                indices.append(contentsOf: [base, base + 1, base + 2, base, base + 2, base + 3,
                                            base, base + 2, base + 1, base, base + 3, base + 2])
                uvs.append(contentsOf: [uv, uv, uv, uv])
            }
        }

        var descriptor = MeshDescriptor(name: "SurfelCloud")
        descriptor.positions = MeshBuffers.Positions(positions)
        descriptor.textureCoordinates = MeshBuffers.TextureCoordinates(uvs)
        descriptor.primitives = .triangles(indices)

        if let tex = makeRGBTexture(colors: atlasColors, width: atlasSide, height: atlasSide) {
            var mat = UnlitMaterial()
            mat.color = .init(texture: .init(tex))
            self.realColorMaterial = mat
        }

        guard let resource = try? MeshResource.generate(from: [descriptor]) else { return nil }
        return ModelEntity(mesh: resource)
    }

    public func updateCameraTrajectory(_ poses: [[Float]]?, activeIndex: Int?) {
        trajectoryContainer.children.removeAll()
        guard let poses, !poses.isEmpty else { return }

        let coneMesh = Self.makeFrustumMesh()
        var passiveMat = UnlitMaterial(color: UIColor(white: 0.85, alpha: 0.25))
        passiveMat.blending = .transparent(opacity: 0.25)
        let activeMat = UnlitMaterial(color: UIColor(red: 0.16, green: 0.90, blue: 0.82, alpha: 0.95))

        for (idx, raw) in poses.enumerated() where raw.count == 16 {
            let mat = (idx == activeIndex) ? activeMat : passiveMat
            let cone = ModelEntity(mesh: coneMesh, materials: [mat])
            var m = simd_float4x4(
                SIMD4<Float>(raw[0], raw[1], raw[2], raw[3]),
                SIMD4<Float>(raw[4], raw[5], raw[6], raw[7]),
                SIMD4<Float>(raw[8], raw[9], raw[10], raw[11]),
                SIMD4<Float>(raw[12], raw[13], raw[14], raw[15])
            )
            m.columns.3.x -= meshCenterOffset.x
            m.columns.3.y -= meshCenterOffset.y
            m.columns.3.z -= meshCenterOffset.z
            cone.transform = Transform(matrix: m)
            if idx == activeIndex {
                cone.scale = SIMD3<Float>(repeating: 1.45)
            }
            trajectoryContainer.addChild(cone)
        }
    }

    public func renderMeasurementLine(from pA: [Double], to pB: [Double]?) {
        measureContainer.children.removeAll()
        guard pA.count == 3 else { return }
        let a = SIMD3<Float>(Float(pA[0]), Float(pA[1]), Float(pA[2])) - meshCenterOffset
        let pinMesh = MeshResource.generateSphere(radius: 0.012)
        let pinMat = UnlitMaterial(color: .white)

        let pinA = ModelEntity(mesh: pinMesh, materials: [pinMat])
        pinA.position = a
        measureContainer.addChild(pinA)

        guard let pB, pB.count == 3 else { return }
        let b = SIMD3<Float>(Float(pB[0]), Float(pB[1]), Float(pB[2])) - meshCenterOffset
        let pinB = ModelEntity(mesh: pinMesh, materials: [pinMat])
        pinB.position = b
        measureContainer.addChild(pinB)

        let delta = b - a
        let length = simd_length(delta)
        guard length > 0.001 else { return }

        let lineMesh = MeshResource.generateBox(width: 0.006, height: length, depth: 0.006, cornerRadius: 0.003)
        let lineMat = UnlitMaterial(color: UIColor(red: 0.16, green: 0.90, blue: 0.82, alpha: 1.0))
        let line = ModelEntity(mesh: lineMesh, materials: [lineMat])
        line.position = (a + b) * 0.5
        let dir = simd_normalize(delta)
        let up = SIMD3<Float>(0, 1, 0)
        let dotVal = simd_clamp(simd_dot(up, dir), -1.0, 1.0)
        if abs(dotVal) < 0.9999 {
            line.orientation = simd_quatf(angle: acos(dotVal), axis: simd_normalize(simd_cross(up, dir)))
        }
        measureContainer.addChild(line)
    }

    public func clearMeasurementLine() {
        measureContainer.children.removeAll()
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

    public func beginOrbit(viewportSize: CGSize? = nil) {
        stopInertiaLoop()
        orbitCamera.cancelInertia()
        let size = viewportSize ?? arView?.bounds.size ?? CGSize(width: 390, height: 844)
        let aspect = Float(size.width / max(1, size.height))
        if let bvh = meshBVH {
            let ray = orbitCamera.rayForNormalizedScreen(nx: 0, ny: 0, aspect: aspect)
            if let hit = bvh.raycast(origin: ray.origin + meshCenterOffset, direction: ray.direction) {
                orbitCamera.focus(on: hit.position - meshCenterOffset)
                onCameraChanged?()
            }
        }
    }

    public func orbit(deltaX: Float, deltaY: Float) {
        orbitCamera.orbit(deltaX: deltaX, deltaY: deltaY)
        applyCameraTransform()
    }

    public func endOrbit(velocityX: Float, velocityY: Float) {
        orbitCamera.endOrbit(velocityX: velocityX, velocityY: velocityY)
        if simd_length(orbitCamera.inertiaVelocity) > 2.0 {
            startInertiaLoop()
        }
    }

    public func zoom(scaleFactor: Float, focalX: Float = 0, focalY: Float = 0, viewportSize: CGSize? = nil) {
        stopInertiaLoop()
        let size = viewportSize ?? arView?.bounds.size ?? CGSize(width: 390, height: 844)
        let aspect = Float(size.width / max(1, size.height))
        orbitCamera.zoom(scaleFactor: scaleFactor, focalNX: focalX, focalNY: focalY, aspect: aspect)
        applyCameraTransform()
    }

    public func pan(deltaX: Float, deltaY: Float, viewportHeight: Float? = nil) {
        stopInertiaLoop()
        let viewH = viewportHeight ?? Float(arView?.bounds.height ?? 844)
        orbitCamera.pan(deltaX: deltaX, deltaY: deltaY, viewportHeight: viewH)
        applyCameraTransform()
    }

    public func resetCamera() {
        stopInertiaLoop()
        orbitCamera.reset()
        applyCameraTransform()
    }

    private func startInertiaLoop() {
        stopInertiaLoop()
        lastInertiaTimestamp = CACurrentMediaTime()
        let proxy = DisplayLinkProxy { [weak self] link in
            Task { @MainActor [weak self] in
                self?.handleInertiaTick(link)
            }
        }
        let link = CADisplayLink(target: proxy, selector: #selector(DisplayLinkProxy.tick(_:)))
        link.add(to: .main, forMode: .common)
        inertiaProxy = proxy
        inertiaDisplayLink = link
    }

    private func stopInertiaLoop() {
        inertiaDisplayLink?.invalidate()
        inertiaDisplayLink = nil
        inertiaProxy = nil
    }

    private func handleInertiaTick(_ link: CADisplayLink) {
        let now = link.timestamp
        let dt = Float(max(0.0, min(0.05, now - lastInertiaTimestamp)))
        lastInertiaTimestamp = now
        if orbitCamera.stepInertia(dt: dt) {
            applyCameraTransform()
        } else {
            stopInertiaLoop()
        }
    }

    public func renderControlPointPins(_ points: [ControlPoint]) {
        gcpPinContainer.children.removeAll()
        let sphere = MeshResource.generateSphere(radius: 0.018)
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

    /// Exact Möller–Trumbore raycast in unscaled local metric space using `orbitCamera` + `MeshBVH`.
    /// Works identically regardless of whether the user is viewing the 3DGS canvas or the Mesh canvas.
    public func probeElevation(at screenPoint: CGPoint, in viewportSize: CGSize? = nil) -> ElevationProbeReading? {
        let size = viewportSize ?? ((arView?.bounds.width ?? 0) > 1 ? arView!.bounds.size : activeViewportSize)
        guard size.width > 1, size.height > 1 else { return nil }
        var localPoint: SIMD3<Float>?

        if let bvh = meshBVH {
            let nx = Float((screenPoint.x / size.width) * 2.0 - 1.0)
            let ny = Float(1.0 - (screenPoint.y / size.height) * 2.0)
            let aspect = Float(size.width / size.height)
            let ray = orbitCamera.rayForNormalizedScreen(nx: nx, ny: ny, aspect: aspect)
            if let hit = bvh.raycast(origin: ray.origin + meshCenterOffset, direction: ray.direction) {
                localPoint = hit.position
            }
        }

        if localPoint == nil, let arView, let target = terrainEntity {
            let hits = arView.hitTest(screenPoint)
            if let surfaceHit = hits.first(where: { $0.entity === target || $0.entity.parent === target }) ?? hits.first {
                localPoint = target.convert(position: surfaceHit.position, from: nil)
            }
        }

        guard let local = localPoint else { return nil }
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

    public func probeScreenCenter(in viewportSize: CGSize? = nil) -> ElevationProbeReading? {
        let size = viewportSize ?? ((arView?.bounds.width ?? 0) > 1 ? arView!.bounds.size : activeViewportSize)
        guard size.width > 1, size.height > 1 else { return nil }
        let center = CGPoint(x: size.width * 0.5, y: size.height * 0.5)
        return probeElevation(at: center, in: size)
    }

    public func focusOnLocalPoint(_ point: [Double]) {
        guard point.count == 3 else { return }
        let p = SIMD3<Float>(Float(point[0]), Float(point[1]), Float(point[2])) - meshCenterOffset
        orbitCamera.focus(on: p)
        applyCameraTransform()
    }

    private func applyCameraTransform() {
        let clip = orbitCamera.dynamicClipPlanes
        perspectiveCamera.camera.fieldOfViewInDegrees = orbitCamera.fovYRadians * 180.0 / .pi
        perspectiveCamera.camera.near = clip.near
        perspectiveCamera.camera.far = clip.far
        terrainRoot.transform = Transform(matrix: orbitCamera.inverseSceneTransformMatrix)
        onCameraChanged?()
    }

    private func buildHypsometricMaterial() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let library = device.makeDefaultLibrary() else {
            return
        }
        let surfaceShader = CustomMaterial.SurfaceShader(named: "elevation_terrain_surface", in: library)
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

    private static func makeFrustumMesh() -> MeshResource {
        let w: Float = 0.028, h: Float = 0.019, d: Float = -0.052
        let apex = SIMD3<Float>(0, 0, 0)
        let c0 = SIMD3<Float>(-w,  h, d)
        let c1 = SIMD3<Float>( w,  h, d)
        let c2 = SIMD3<Float>( w, -h, d)
        let c3 = SIMD3<Float>(-w, -h, d)
        let edges: [(SIMD3<Float>, SIMD3<Float>)] = [
            (apex, c0), (apex, c1), (apex, c2), (apex, c3),
            (c0, c1), (c1, c2), (c2, c3), (c3, c0)
        ]
        var pos: [SIMD3<Float>] = []
        var idx: [UInt32] = []
        let r: Float = 0.0014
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
        return (try? MeshResource.generate(from: [desc])) ?? MeshResource.generateBox(size: 0.02)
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
                shouldInterpolate: false,
                intent: .defaultIntent
              ) else {
            return nil
        }
        return try? TextureResource(image: cgImage, options: .init(semantic: .color))
    }
}

private final class DisplayLinkProxy: NSObject {
    private let handler: (CADisplayLink) -> Void
    init(handler: @escaping (CADisplayLink) -> Void) {
        self.handler = handler
    }
    @objc func tick(_ link: CADisplayLink) {
        handler(link)
    }
}

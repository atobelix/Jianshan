import Foundation
import Metal
import MetalKit
import simd
import MetalSplatter
import SplatIO

/// Real-time 3D Gaussian Splatting viewport controller powered by MetalSplatter (MIT).
/// - Shares the exact `OrbitCameraController` & `meshCenterOffset` with `TerrainSceneController`
///   so switching between 3DGS and Mesh preserves viewpoint, zoom, and raycast measurements.
/// - Restores exported 3DGS PLY/SPZ files (turned 180° about Z per standard 3DGS convention)
///   back into canonical ARKit Y-up world coordinates so 3DGS and GOF-TSDF Mesh align 1:1.
@MainActor
public final class GaussianViewportController: NSObject, MTKViewDelegate {

    public private(set) var hasLoadedSplat: Bool = false
    public private(set) var splatCount: Int = 0
    public private(set) var loadError: String?

    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let orbitCamera: OrbitCameraController
    private let centerOffsetProvider: @MainActor () -> SIMD3<Float>
    private let onBoundsReady: (@MainActor (SIMD3<Float>, Float) -> Void)?
    private let onViewportSizeChanged: (@MainActor (CGSize) -> Void)?

    private var renderer: SplatRenderer?
    private weak var mtkView: MTKView?
    private var drawableSize: CGSize = CGSize(width: 1, height: 1)
    private var needsRedraw: Bool = true
    private var loadTask: Task<Void, Never>?

    public init(
        orbitCamera: OrbitCameraController? = nil,
        centerOffsetProvider: @escaping @MainActor () -> SIMD3<Float> = { .zero },
        onBoundsReady: (@MainActor (SIMD3<Float>, Float) -> Void)? = nil,
        onViewportSizeChanged: (@MainActor (CGSize) -> Void)? = nil
    ) {
        let dev = MTLCreateSystemDefaultDevice()
        self.device = dev
        self.commandQueue = dev?.makeCommandQueue()
        self.orbitCamera = orbitCamera ?? OrbitCameraController()
        self.centerOffsetProvider = centerOffsetProvider
        self.onBoundsReady = onBoundsReady
        self.onViewportSizeChanged = onViewportSizeChanged
        super.init()
        // Initialize SplatRenderer eagerly so `loadSplat(at:)` succeeds even before `attach(to:)`.
        if let dev {
            do {
                let r = try SplatRenderer(
                    device: dev,
                    colorFormat: .bgra8Unorm,
                    depthFormat: .depth32Float,
                    sampleCount: 1,
                    maxViewCount: 1,
                    maxSimultaneousRenders: 3
                )
                r.transparencyMode = .movement
                r.stochasticTemporalAccumulation = true
                self.renderer = r
            } catch {
                self.loadError = error.localizedDescription
            }
        }
    }

    public func attach(to view: MTKView) {
        self.mtkView = view
        guard let device else { return }
        view.device = device
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.depthStencilAttachmentTextureUsage = [.renderTarget, .shaderRead]
        view.framebufferOnly = false
        view.clearColor = MTLClearColor(red: 0.05, green: 0.06, blue: 0.08, alpha: 1.0)
        view.preferredFramesPerSecond = 60
        view.isPaused = false
        view.enableSetNeedsDisplay = false
        view.delegate = self

        drawableSize = view.drawableSize
        if view.bounds.width > 1, view.bounds.height > 1 {
            onViewportSizeChanged?(view.bounds.size)
        }
        wakeRenderer()
    }

    public func loadSplat(at url: URL) {
        loadTask?.cancel()
        hasLoadedSplat = false
        splatCount = 0
        loadError = nil

        guard let device, let renderer else {
            loadError = "当前设备不支持 Metal 3DGS 渲染器"
            return
        }

        loadTask = Task { [weak self] in
            do {
                let alignedPoints: [SplatPoint] = try await Task.detached(priority: .userInitiated) {
                    let reader = try AutodetectSceneReader(url)
                    let raw = try await reader.readAll()
                    return Self.unturnAboutZToYUp(raw)
                }.value
                try Task.checkCancellation()

                var minP = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
                var maxP = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
                for p in alignedPoints {
                    minP = simd_min(minP, p.position)
                    maxP = simd_max(maxP, p.position)
                }
                let center = alignedPoints.isEmpty ? .zero : (minP + maxP) * 0.5
                let radius = alignedPoints.isEmpty ? 1.0 : max(0.25, simd_length(maxP - minP) * 0.5)

                let chunk = try SplatChunk(device: device, from: alignedPoints)
                await renderer.removeAllChunks()
                await renderer.addChunk(chunk, sortByLocality: true, enabled: true)

                guard let self, !Task.isCancelled else { return }
                self.onBoundsReady?(center, radius)
                self.splatCount = alignedPoints.count
                self.hasLoadedSplat = true
                self.wakeRenderer()
            } catch is CancellationError {
                return
            } catch {
                guard let self else { return }
                self.loadError = error.localizedDescription
            }
        }
    }

    public func wakeRenderer() {
        needsRedraw = true
        mtkView?.isPaused = false
    }

    // MARK: - MTKViewDelegate

    public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        drawableSize = size
        if view.bounds.width > 1, view.bounds.height > 1 {
            onViewportSizeChanged?(view.bounds.size)
        }
        wakeRenderer()
    }

    public func draw(in view: MTKView) {
        guard hasLoadedSplat,
              let renderer,
              let commandQueue,
              let drawable = view.currentDrawable,
              let renderPass = view.currentRenderPassDescriptor,
              let colorTex = renderPass.colorAttachments[0].texture,
              drawableSize.width > 0, drawableSize.height > 0 else {
            return
        }

        let aspect = max(Float(drawableSize.width / drawableSize.height), 0.2)
        let clip = orbitCamera.dynamicClipPlanes
        let proj = perspectiveProjection(
            fovYRadians: orbitCamera.fovYRadians,
            aspect: aspect,
            near: clip.near,
            far: clip.far
        )
        let offset = centerOffsetProvider()
        var centerShift = matrix_identity_float4x4
        centerShift.columns.3 = SIMD4<Float>(-offset.x, -offset.y, -offset.z, 1.0)
        let viewMat = orbitCamera.inverseSceneTransformMatrix * centerShift

        let viewport = MTLViewport(
            originX: 0, originY: 0,
            width: Double(drawableSize.width), height: Double(drawableSize.height),
            znear: 0, zfar: 1
        )
        let descriptor = SplatRenderer.ViewportDescriptor(
            viewport: viewport,
            projectionMatrix: proj,
            viewMatrix: viewMat,
            screenSize: SIMD2<Int>(Int(drawableSize.width), Int(drawableSize.height))
        )

        guard let cmd = commandQueue.makeCommandBuffer() else { return }
        do {
            let rendered = try renderer.render(
                viewports: [descriptor],
                colorTexture: colorTex,
                colorStoreAction: .store,
                depthTexture: renderPass.depthAttachment.texture,
                rasterizationRateMap: nil,
                renderTargetArrayLength: 1,
                to: cmd
            )
            if rendered {
                cmd.present(drawable)
                cmd.commit()
                if renderer.lastRenderWasFinal && !needsRedraw {
                    view.isPaused = true
                }
                needsRedraw = false
            }
        } catch {
            loadError = error.localizedDescription
        }
    }

    /// Reverses the standard 180° Z-axis turn applied during 3DGS PLY/SPZ export (`yUpWorld: true`)
    /// so rendered Gaussians align 1:1 with the ARKit Y-up world coordinates of `raw_mesh.obj`.
    public nonisolated static func unturnAboutZToYUp(_ points: [SplatPoint]) -> [SplatPoint] {
        let halfTurnZ = simd_quatf(ix: 0, iy: 0, iz: 1, r: 0)
        return points.map { pt in
            let pos = SIMD3<Float>(-pt.position.x, -pt.position.y, pt.position.z)
            let rot = simd_normalize(halfTurnZ * pt.rotation)
            let color: SplatPoint.Color
            if case let .sphericalHarmonicFloat(coeffs) = pt.color, coeffs.count > 1 {
                var turnedCoeffs = coeffs
                for idx in 1..<coeffs.count {
                    let c = idx - 1
                    let l = Int(Double(c + 1).squareRoot())
                    let m = c + 1 - l * l - l
                    if m % 2 != 0 {
                        turnedCoeffs[idx] = -coeffs[idx]
                    }
                }
                color = .sphericalHarmonicFloat(turnedCoeffs)
            } else {
                color = pt.color
            }
            return SplatPoint(
                position: pos,
                color: color,
                opacity: pt.opacity,
                scale: pt.scale,
                rotation: rot
            )
        }
    }

    private func perspectiveProjection(fovYRadians: Float, aspect: Float, near: Float, far: Float) -> simd_float4x4 {
        let ys = 1.0 / tanf(fovYRadians * 0.5)
        let xs = ys / aspect
        let zs = far / (near - far)
        return simd_float4x4(
            SIMD4<Float>(xs, 0, 0, 0),
            SIMD4<Float>(0, ys, 0, 0),
            SIMD4<Float>(0, 0, zs, -1),
            SIMD4<Float>(0, 0, near * zs, 0)
        )
    }
}

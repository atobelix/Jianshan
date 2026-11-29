import Foundation
import Metal
import MetalKit
import simd
import MetalSplatter
import SplatIO

/// Real-time 3D Gaussian Splatting viewport controller powered by MetalSplatter (MIT).
/// Uses non-sRGB `.bgra8Unorm` so compositing matches training sRGB space (see Vendor/MetalSplatter/VENDORED.md),
/// enables `.movement` stochastic transparency + SteadySplats temporal accumulation, and pauses the MTKView
/// once `lastRenderWasFinal` is reached to avoid idle GPU/battery drain.
@MainActor
public final class GaussianViewportController: NSObject, MTKViewDelegate {

    public private(set) var hasLoadedSplat: Bool = false
    public private(set) var splatCount: Int = 0
    public private(set) var loadError: String?

    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private var renderer: SplatRenderer?
    private weak var mtkView: MTKView?

    private var drawableSize: CGSize = CGSize(width: 1, height: 1)
    private var cameraYaw: Float = 0.0
    private var cameraPitch: Float = 0.25
    private var cameraDistance: Float = 2.4
    private var cameraTarget: SIMD3<Float> = .zero
    private var needsRedraw: Bool = true
    private var loadTask: Task<Void, Never>?

    public override init() {
        let dev = MTLCreateSystemDefaultDevice()
        self.device = dev
        self.commandQueue = dev?.makeCommandQueue()
        super.init()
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

        if renderer == nil {
            do {
                let r = try SplatRenderer(
                    device: device,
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
        drawableSize = view.drawableSize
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
                let points: [SplatPoint] = try await Task.detached(priority: .userInitiated) {
                    let reader = try AutodetectSceneReader(url)
                    return try await reader.readAll()
                }.value
                try Task.checkCancellation()

                var minP = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
                var maxP = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
                for p in points {
                    let v = SIMD3<Float>(p.position.x, p.position.y, p.position.z)
                    minP = simd_min(minP, v)
                    maxP = simd_max(maxP, v)
                }
                let center = points.isEmpty ? .zero : (minP + maxP) * 0.5
                let radius = points.isEmpty ? 1.0 : max(0.3, simd_length(maxP - minP) * 0.5)

                let chunk = try SplatChunk(device: device, from: points)
                await renderer.removeAllChunks()
                await renderer.addChunk(chunk, sortByLocality: true, enabled: true)

                guard let self, !Task.isCancelled else { return }
                self.cameraTarget = center
                self.cameraDistance = max(0.8, radius * 2.2)
                self.splatCount = points.count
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

    // MARK: - Orbit Camera Controls

    public func orbit(deltaX: Float, deltaY: Float) {
        cameraYaw -= deltaX * 0.008
        cameraPitch = max(-1.45, min(1.45, cameraPitch + deltaY * 0.008))
        wakeRenderer()
    }

    public func pan(deltaX: Float, deltaY: Float) {
        let scale = cameraDistance * 0.0018
        let right = SIMD3<Float>(cos(cameraYaw), 0, -sin(cameraYaw))
        let up = SIMD3<Float>(0, 1, 0)
        cameraTarget -= right * (deltaX * scale)
        cameraTarget += up * (deltaY * scale)
        wakeRenderer()
    }

    public func zoom(scaleFactor: Float) {
        guard scaleFactor.isFinite, scaleFactor > 0.01 else { return }
        cameraDistance = max(0.25, min(40.0, cameraDistance / scaleFactor))
        wakeRenderer()
    }

    public func resetCamera() {
        cameraYaw = 0.0
        cameraPitch = 0.25
        wakeRenderer()
    }

    private func wakeRenderer() {
        needsRedraw = true
        mtkView?.isPaused = false
    }

    // MARK: - MTKViewDelegate

    public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        drawableSize = size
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
        let proj = perspectiveProjection(fovYRadians: 55.0 * .pi / 180.0, aspect: aspect, near: 0.05, far: 120.0)
        let eye = cameraTarget + SIMD3<Float>(
            cameraDistance * cos(cameraPitch) * sin(cameraYaw),
            cameraDistance * sin(cameraPitch),
            cameraDistance * cos(cameraPitch) * cos(cameraYaw)
        )
        let viewMat = lookAt(eye: eye, target: cameraTarget, up: SIMD3<Float>(0, 1, 0))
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

    private func lookAt(eye: SIMD3<Float>, target: SIMD3<Float>, up: SIMD3<Float>) -> simd_float4x4 {
        let z = simd_normalize(eye - target)
        let x = simd_normalize(simd_cross(up, z))
        let y = simd_cross(z, x)
        return simd_float4x4(
            SIMD4<Float>(x.x, y.x, z.x, 0),
            SIMD4<Float>(x.y, y.y, z.y, 0),
            SIMD4<Float>(x.z, y.z, z.z, 0),
            SIMD4<Float>(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1)
        )
    }
}

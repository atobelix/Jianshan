import Foundation
import UIKit
import Metal
import MetalKit
import CoreVideo
import ARKit
import simd
import os

/// Single-MTKView live scan renderer (RFC v3.0 §5.1):
/// - Pass 0: Zero-copy `CVMetalTextureCache` YCbCr -> RGB camera feed (60fps, zero lag).
/// - Pass 1 (recording only): Instanced 7-level multi-resolution Gaussian Surfels from Streaming MVS.
/// - Pass 2 (recording only): Semi-transparent camera frustum trajectory lines.
public final class LiveScanMetalView: MTKView, MTKViewDelegate {
    private struct GPUSurfel {
        var position: SIMD3<Float>
        var sigma: Float
        var normal: SIMD3<Float>
        var rgba8: UInt32
    }

    private struct CameraUniforms {
        var displayTransform: simd_float3x3
    }

    private struct SurfelUniforms {
        var viewProjection: simd_float4x4
        var cameraPosition: SIMD4<Float>
        var extentSigmas: Float
        var minFacingCosine: Float
    }

    private struct MeshUniforms {
        var viewProjection: simd_float4x4
    }

    private struct RenderState {
        var latestFrame: ARFrame?
        var isScanningActive: Bool = false
        var surfelBuffer: MTLBuffer?
        var surfelCount: Int = 0
        var wireframeBuffer: MTLBuffer?
        var wireframeVertexCount: Int = 0
        var frustumBuffer: MTLBuffer?
        var frustumVertexCount: Int = 0
    }

    private let stateLock = OSAllocatedUnfairLock(initialState: RenderState())
    private var commandQueue: MTLCommandQueue?
    private var textureCache: CVMetalTextureCache?

    private var cameraPSO: MTLRenderPipelineState?
    private var surfelPSO: MTLRenderPipelineState?
    private var wireframePSO: MTLRenderPipelineState?
    private var frustumPSO: MTLRenderPipelineState?
    private var depthDisabledDSS: MTLDepthStencilState?

    public init(frame: CGRect = .zero) {
        let dev = MTLCreateSystemDefaultDevice()
        super.init(frame: frame, device: dev)
        self.delegate = self
        self.colorPixelFormat = .bgra8Unorm
        self.depthStencilPixelFormat = .depth32Float_stencil8
        self.framebufferOnly = true
        self.preferredFramesPerSecond = 60
        self.isPaused = false
        self.enableSetNeedsDisplay = false
        setupMetal()
    }

    required init(coder: NSCoder) {
        super.init(coder: coder)
        self.device = MTLCreateSystemDefaultDevice()
        self.delegate = self
        setupMetal()
    }

    private func setupMetal() {
        guard let device else { return }
        commandQueue = device.makeCommandQueue()
        CVMetalTextureCacheCreate(nil, nil, device, nil, &textureCache)

        guard let lib = try? device.makeDefaultLibrary(bundle: Bundle.module) else { return }

        // Pass 0: Camera feed
        let camDesc = MTLRenderPipelineDescriptor()
        camDesc.vertexFunction = lib.makeFunction(name: "live_camera_vertex")
        camDesc.fragmentFunction = lib.makeFunction(name: "live_camera_fragment")
        camDesc.colorAttachments[0].pixelFormat = colorPixelFormat
        camDesc.depthAttachmentPixelFormat = depthStencilPixelFormat
        camDesc.stencilAttachmentPixelFormat = depthStencilPixelFormat
        cameraPSO = try? device.makeRenderPipelineState(descriptor: camDesc)

        // Pass 1: Instanced Gaussian Surfels (alpha-blended over camera feed)
        let surfelDesc = MTLRenderPipelineDescriptor()
        surfelDesc.vertexFunction = lib.makeFunction(name: "live_surfel_vertex")
        surfelDesc.fragmentFunction = lib.makeFunction(name: "live_surfel_fragment")
        surfelDesc.colorAttachments[0].pixelFormat = colorPixelFormat
        surfelDesc.colorAttachments[0].isBlendingEnabled = true
        surfelDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        surfelDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        surfelDesc.colorAttachments[0].sourceAlphaBlendFactor = .one
        surfelDesc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        surfelDesc.depthAttachmentPixelFormat = depthStencilPixelFormat
        surfelDesc.stencilAttachmentPixelFormat = depthStencilPixelFormat
        surfelPSO = try? device.makeRenderPipelineState(descriptor: surfelDesc)

        // Pass 1b: Crisp 3D Triangle Wireframe Mesh
        let wireDesc = MTLRenderPipelineDescriptor()
        wireDesc.vertexFunction = lib.makeFunction(name: "live_wireframe_vertex")
        wireDesc.fragmentFunction = lib.makeFunction(name: "live_wireframe_fragment")
        wireDesc.colorAttachments[0].pixelFormat = colorPixelFormat
        wireDesc.colorAttachments[0].isBlendingEnabled = true
        wireDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        wireDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        wireDesc.depthAttachmentPixelFormat = depthStencilPixelFormat
        wireDesc.stencilAttachmentPixelFormat = depthStencilPixelFormat
        wireframePSO = try? device.makeRenderPipelineState(descriptor: wireDesc)

        // Pass 2: Frustum lines
        let frustDesc = MTLRenderPipelineDescriptor()
        frustDesc.vertexFunction = lib.makeFunction(name: "live_frustum_vertex")
        frustDesc.fragmentFunction = lib.makeFunction(name: "live_frustum_fragment")
        frustDesc.colorAttachments[0].pixelFormat = colorPixelFormat
        frustDesc.colorAttachments[0].isBlendingEnabled = true
        frustDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        frustDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        frustDesc.depthAttachmentPixelFormat = depthStencilPixelFormat
        frustDesc.stencilAttachmentPixelFormat = depthStencilPixelFormat
        frustumPSO = try? device.makeRenderPipelineState(descriptor: frustDesc)

        let offDss = MTLDepthStencilDescriptor()
        offDss.depthCompareFunction = .always
        offDss.isDepthWriteEnabled = false
        depthDisabledDSS = device.makeDepthStencilState(descriptor: offDss)
    }

    public func updateARFrame(_ frame: ARFrame) {
        stateLock.withLock { $0.latestFrame = frame }
    }

    public func setScanningActive(_ active: Bool) {
        stateLock.withLock { $0.isScanningActive = active }
    }

    /// Packs and swaps back-to-front sorted 7-level surfels into a GPU buffer.
    public func updateSurfels(_ surfels: [CaptureSurfelMap.Surfel], eye: SIMD3<Float>) {
        guard let device else { return }
        guard !surfels.isEmpty else {
            stateLock.withLock {
                $0.surfelBuffer = nil
                $0.surfelCount = 0
            }
            return
        }

        let sorted = surfels.sorted { a, b in
            let da = a.position - eye
            let db = b.position - eye
            return simd_dot(da, da) > simd_dot(db, db)
        }
        let capped = sorted.prefix(65_000)
        var packed: [GPUSurfel] = []
        packed.reserveCapacity(capped.count)
        for s in capped {
            let r = UInt32(clamping: Int((s.color.x * 255.0).rounded()))
            let g = UInt32(clamping: Int((s.color.y * 255.0).rounded()))
            let b = UInt32(clamping: Int((s.color.z * 255.0).rounded()))
            let a = UInt32(clamping: Int((s.splatOpacity * 215.0).rounded()))
            let rgba = r | (g << 8) | (b << 16) | (a << 24)
            let crispSigma = min(0.008, max(0.003, s.splatSigma * 0.45))
            packed.append(GPUSurfel(position: s.position, sigma: crispSigma, normal: s.normal, rgba8: rgba))
        }
        guard !packed.isEmpty,
              let buf = device.makeBuffer(bytes: packed, length: packed.count * MemoryLayout<GPUSurfel>.stride, options: .storageModeShared) else {
            return
        }
        stateLock.withLock {
            $0.surfelBuffer = buf
            $0.surfelCount = packed.count
        }
    }

    public func updateWireframeEdges(_ vertices: [SIMD3<Float>]) {
        guard let device else { return }
        guard vertices.count >= 2 else {
            stateLock.withLock {
                $0.wireframeBuffer = nil
                $0.wireframeVertexCount = 0
            }
            return
        }
        let capped = Array(vertices.prefix(120_000))
        guard let buf = device.makeBuffer(bytes: capped, length: capped.count * MemoryLayout<SIMD3<Float>>.stride, options: .storageModeShared) else {
            return
        }
        stateLock.withLock {
            $0.wireframeBuffer = buf
            $0.wireframeVertexCount = capped.count
        }
    }

    public func updateFrustums(_ transforms: [simd_float4x4]) {
        guard let device else { return }
        guard !transforms.isEmpty else {
            stateLock.withLock {
                $0.frustumBuffer = nil
                $0.frustumVertexCount = 0
            }
            return
        }
        let w: Float = 0.020, h: Float = 0.014, d: Float = -0.038
        let localEdges: [(SIMD3<Float>, SIMD3<Float>)] = [
            (.zero, SIMD3(-w, h, d)), (.zero, SIMD3(w, h, d)),
            (.zero, SIMD3(w, -h, d)), (.zero, SIMD3(-w, -h, d)),
            (SIMD3(-w, h, d), SIMD3(w, h, d)), (SIMD3(w, h, d), SIMD3(w, -h, d)),
            (SIMD3(w, -h, d), SIMD3(-w, -h, d)), (SIMD3(-w, -h, d), SIMD3(-w, h, d))
        ]
        var pts: [SIMD3<Float>] = []
        pts.reserveCapacity(transforms.count * 16)
        for m in transforms.suffix(60) {
            for (a, b) in localEdges {
                let wa = m * SIMD4<Float>(a, 1.0)
                let wb = m * SIMD4<Float>(b, 1.0)
                pts.append(SIMD3<Float>(wa.x, wa.y, wa.z))
                pts.append(SIMD3<Float>(wb.x, wb.y, wb.z))
            }
        }
        guard let buf = device.makeBuffer(bytes: pts, length: pts.count * MemoryLayout<SIMD3<Float>>.stride, options: .storageModeShared) else {
            return
        }
        stateLock.withLock {
            $0.frustumBuffer = buf
            $0.frustumVertexCount = pts.count
        }
    }

    public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    public func draw(in view: MTKView) {
        let snapshot = stateLock.withLock { $0 }
        guard let frame = snapshot.latestFrame,
              let commandQueue,
              let drawable = currentDrawable,
              let rpd = currentRenderPassDescriptor else {
            return
        }
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        rpd.colorAttachments[0].loadAction = .clear
        rpd.depthAttachment.clearDepth = 1.0
        rpd.depthAttachment.loadAction = .clear
        rpd.stencilAttachment.clearStencil = 0
        rpd.stencilAttachment.loadAction = .clear

        guard let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeRenderCommandEncoder(descriptor: rpd) else { return }

        let viewSize = bounds.size
        guard viewSize.width > 1, viewSize.height > 1 else {
            enc.endEncoding()
            cmd.present(drawable)
            cmd.commit()
            return
        }

        // Pass 0: Zero-copy YCbCr camera background
        if let cameraPSO, let depthDisabledDSS, let textureCache,
           let (yTex, cbcrTex) = makeCameraTextures(from: frame.capturedImage, cache: textureCache) {
            let disp = frame.displayTransform(for: .portrait, viewportSize: viewSize).inverted()
            var camU = CameraUniforms(displayTransform: simd_float3x3(columns: (
                SIMD3<Float>(Float(disp.a), Float(disp.b), 0),
                SIMD3<Float>(Float(disp.c), Float(disp.d), 0),
                SIMD3<Float>(Float(disp.tx), Float(disp.ty), 1)
            )))
            enc.setRenderPipelineState(cameraPSO)
            enc.setDepthStencilState(depthDisabledDSS)
            enc.setVertexBytes(&camU, length: MemoryLayout<CameraUniforms>.stride, index: 0)
            enc.setFragmentTexture(yTex, index: 0)
            enc.setFragmentTexture(cbcrTex, index: 1)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }

        if !snapshot.isScanningActive {
            enc.endEncoding()
            cmd.present(drawable)
            cmd.commit()
            return
        }

        let viewMat = frame.camera.viewMatrix(for: .portrait)
        let projMat = frame.camera.projectionMatrix(for: .portrait, viewportSize: viewSize, zNear: 0.05, zFar: 25.0)
        let camCol = frame.camera.transform.columns.3

        // Pass 1a: Crisp theme-colored surface micro-dots
        if let sBuf = snapshot.surfelBuffer, snapshot.surfelCount > 0,
           let surfelPSO, let depthDisabledDSS {
            var surfelU = SurfelUniforms(
                viewProjection: projMat * viewMat,
                cameraPosition: SIMD4<Float>(camCol.x, camCol.y, camCol.z, 1.0),
                extentSigmas: 1.0,
                minFacingCosine: 0.9
            )
            enc.setRenderPipelineState(surfelPSO)
            enc.setDepthStencilState(depthDisabledDSS)
            enc.setVertexBuffer(sBuf, offset: 0, index: 0)
            enc.setVertexBytes(&surfelU, length: MemoryLayout<SurfelUniforms>.stride, index: 1)
            enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: snapshot.surfelCount)
        }

        // Pass 1b: Crisp 3D triangle wireframe mesh
        if let wBuf = snapshot.wireframeBuffer, snapshot.wireframeVertexCount >= 2,
           let wireframePSO, let depthDisabledDSS {
            var wireU = MeshUniforms(viewProjection: projMat * viewMat)
            enc.setRenderPipelineState(wireframePSO)
            enc.setDepthStencilState(depthDisabledDSS)
            enc.setVertexBuffer(wBuf, offset: 0, index: 0)
            enc.setVertexBytes(&wireU, length: MemoryLayout<MeshUniforms>.stride, index: 1)
            enc.drawPrimitives(type: .line, vertexStart: 0, vertexCount: snapshot.wireframeVertexCount)
        }

        // Pass 2: Camera frustum trajectory lines
        if let fBuf = snapshot.frustumBuffer, snapshot.frustumVertexCount >= 2,
           let frustumPSO, let depthDisabledDSS {
            var meshU = MeshUniforms(viewProjection: projMat * viewMat)
            enc.setRenderPipelineState(frustumPSO)
            enc.setDepthStencilState(depthDisabledDSS)
            enc.setVertexBuffer(fBuf, offset: 0, index: 0)
            enc.setVertexBytes(&meshU, length: MemoryLayout<MeshUniforms>.stride, index: 1)
            enc.drawPrimitives(type: .line, vertexStart: 0, vertexCount: snapshot.frustumVertexCount)
        }

        enc.endEncoding()
        cmd.present(drawable)
        cmd.commit()
    }

    private func makeCameraTextures(
        from pixelBuffer: CVPixelBuffer,
        cache: CVMetalTextureCache
    ) -> (MTLTexture, MTLTexture)? {
        guard CVPixelBufferGetPlaneCount(pixelBuffer) >= 2 else { return nil }
        var cvY: CVMetalTexture?
        var cvCbCr: CVMetalTexture?
        let yW = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
        let yH = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
        let cW = CVPixelBufferGetWidthOfPlane(pixelBuffer, 1)
        let cH = CVPixelBufferGetHeightOfPlane(pixelBuffer, 1)

        guard CVMetalTextureCacheCreateTextureFromImage(nil, cache, pixelBuffer, nil, .r8Unorm, yW, yH, 0, &cvY) == kCVReturnSuccess,
              CVMetalTextureCacheCreateTextureFromImage(nil, cache, pixelBuffer, nil, .rg8Unorm, cW, cH, 1, &cvCbCr) == kCVReturnSuccess,
              let cvY, let cvCbCr,
              let yTex = CVMetalTextureGetTexture(cvY),
              let cbcrTex = CVMetalTextureGetTexture(cvCbCr) else {
            return nil
        }
        return (yTex, cbcrTex)
    }
}

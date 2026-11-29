import Foundation
import UIKit
import Metal
import MetalKit
import CoreVideo
import ARKit
import simd
import os

/// Single-MTKView live scan renderer (Pure Metal, Apple5 / A12+ compatible):
/// - Pass 0: Zero-copy `CVMetalTextureCache` YCbCr -> RGB camera feed (60fps, zero lag).
/// - Pass 1a (recording only): Z-buffered translucent coverage surface of the single continuous adaptive mesh
///   (warm amber on coarse uncovered areas, calm theme-teal on tightly fitted refined areas).
/// - Pass 1b (recording only): Depth-biased crisp triangle wireframe edges showing live subdivision.
/// - Pass 2 (recording only): Semi-transparent camera frustum trajectory lines.
public final class LiveScanMetalView: MTKView, MTKViewDelegate {
    private struct CameraUniforms {
        var displayTransform: simd_float3x3
    }

    private struct MeshUniforms {
        var viewProjection: simd_float4x4
    }

    private struct RenderState {
        var latestFrame: ARFrame?
        var isScanningActive: Bool = false
        var fillBuffer: MTLBuffer?
        var fillVertexCount: Int = 0
        var wireframeBuffer: MTLBuffer?
        var wireframeVertexCount: Int = 0
        var frustumBuffer: MTLBuffer?
        var frustumVertexCount: Int = 0
    }

    private let stateLock = OSAllocatedUnfairLock(initialState: RenderState())
    private var commandQueue: MTLCommandQueue?
    private var textureCache: CVMetalTextureCache?

    private var cameraPSO: MTLRenderPipelineState?
    private var meshFillPSO: MTLRenderPipelineState?
    private var meshWirePSO: MTLRenderPipelineState?
    private var frustumPSO: MTLRenderPipelineState?
    private var depthDisabledDSS: MTLDepthStencilState?
    private var depthWriteDSS: MTLDepthStencilState?
    private var depthTestReadOnlyDSS: MTLDepthStencilState?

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

        // Pass 1a: Adaptive mesh translucent coverage fill
        let fillDesc = MTLRenderPipelineDescriptor()
        fillDesc.vertexFunction = lib.makeFunction(name: "live_mesh_vertex")
        fillDesc.fragmentFunction = lib.makeFunction(name: "live_mesh_fill_fragment")
        fillDesc.colorAttachments[0].pixelFormat = colorPixelFormat
        fillDesc.colorAttachments[0].isBlendingEnabled = true
        fillDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        fillDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        fillDesc.depthAttachmentPixelFormat = depthStencilPixelFormat
        fillDesc.stencilAttachmentPixelFormat = depthStencilPixelFormat
        meshFillPSO = try? device.makeRenderPipelineState(descriptor: fillDesc)

        // Pass 1b: Adaptive mesh crisp triangle wireframe
        let wireDesc = MTLRenderPipelineDescriptor()
        wireDesc.vertexFunction = lib.makeFunction(name: "live_mesh_vertex")
        wireDesc.fragmentFunction = lib.makeFunction(name: "live_mesh_wireframe_fragment")
        wireDesc.colorAttachments[0].pixelFormat = colorPixelFormat
        wireDesc.colorAttachments[0].isBlendingEnabled = true
        wireDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        wireDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        wireDesc.depthAttachmentPixelFormat = depthStencilPixelFormat
        wireDesc.stencilAttachmentPixelFormat = depthStencilPixelFormat
        meshWirePSO = try? device.makeRenderPipelineState(descriptor: wireDesc)

        // Pass 2: Frustum lines
        let frustDesc = MTLRenderPipelineDescriptor()
        frustDesc.vertexFunction = lib.makeFunction(name: "live_mesh_vertex")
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

        let writeDss = MTLDepthStencilDescriptor()
        writeDss.depthCompareFunction = .lessEqual
        writeDss.isDepthWriteEnabled = true
        depthWriteDSS = device.makeDepthStencilState(descriptor: writeDss)

        let readDss = MTLDepthStencilDescriptor()
        readDss.depthCompareFunction = .lessEqual
        readDss.isDepthWriteEnabled = false
        depthTestReadOnlyDSS = device.makeDepthStencilState(descriptor: readDss)
    }

    public func updateARFrame(_ frame: ARFrame) {
        stateLock.withLock { $0.latestFrame = frame }
    }

    public func setScanningActive(_ active: Bool) {
        stateLock.withLock { $0.isScanningActive = active }
    }

    public func updateAdaptiveMesh(_ data: AdaptiveSurfaceMesh.MeshRenderData?) {
        guard let device else { return }
        guard let data, !data.fillVertices.isEmpty, !data.edgeVertices.isEmpty else {
            stateLock.withLock {
                $0.fillBuffer = nil
                $0.fillVertexCount = 0
                $0.wireframeBuffer = nil
                $0.wireframeVertexCount = 0
            }
            return
        }
        let fillCapped = Array(data.fillVertices.prefix(90_000))
        let edgeCapped = Array(data.edgeVertices.prefix(180_000))
        guard let fBuf = device.makeBuffer(bytes: fillCapped, length: fillCapped.count * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared),
              let eBuf = device.makeBuffer(bytes: edgeCapped, length: edgeCapped.count * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared) else {
            return
        }
        stateLock.withLock {
            $0.fillBuffer = fBuf
            $0.fillVertexCount = fillCapped.count
            $0.wireframeBuffer = eBuf
            $0.wireframeVertexCount = edgeCapped.count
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
        var pts: [SIMD4<Float>] = []
        pts.reserveCapacity(transforms.count * 16)
        for m in transforms.suffix(60) {
            for (a, b) in localEdges {
                let wa = m * SIMD4<Float>(a, 1.0)
                let wb = m * SIMD4<Float>(b, 1.0)
                pts.append(SIMD4<Float>(wa.x, wa.y, wa.z, 1.0))
                pts.append(SIMD4<Float>(wb.x, wb.y, wb.z, 1.0))
            }
        }
        guard let buf = device.makeBuffer(bytes: pts, length: pts.count * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared) else {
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

        // Pass 0: Zero-copy YCbCr camera background (does not touch depth buffer)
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
        var meshU = MeshUniforms(viewProjection: projMat * viewMat)

        // Pass 1a: Z-buffered translucent coverage fill of the single continuous adaptive mesh
        if let fBuf = snapshot.fillBuffer, snapshot.fillVertexCount >= 3,
           let meshFillPSO, let depthWriteDSS {
            enc.setRenderPipelineState(meshFillPSO)
            enc.setDepthStencilState(depthWriteDSS)
            enc.setDepthBias(0, slopeScale: 0, clamp: 0)
            enc.setVertexBuffer(fBuf, offset: 0, index: 0)
            enc.setVertexBytes(&meshU, length: MemoryLayout<MeshUniforms>.stride, index: 1)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: snapshot.fillVertexCount)
        }

        // Pass 1b: Depth-biased crisp triangle wireframe edges sitting cleanly on top of the surface
        if let wBuf = snapshot.wireframeBuffer, snapshot.wireframeVertexCount >= 2,
           let meshWirePSO, let depthTestReadOnlyDSS {
            enc.setRenderPipelineState(meshWirePSO)
            enc.setDepthStencilState(depthTestReadOnlyDSS)
            enc.setDepthBias(-1.5, slopeScale: -1.5, clamp: 0)
            enc.setVertexBuffer(wBuf, offset: 0, index: 0)
            enc.setVertexBytes(&meshU, length: MemoryLayout<MeshUniforms>.stride, index: 1)
            enc.drawPrimitives(type: .line, vertexStart: 0, vertexCount: snapshot.wireframeVertexCount)
        }

        // Pass 2: Camera frustum trajectory lines
        if let fBuf = snapshot.frustumBuffer, snapshot.frustumVertexCount >= 2,
           let frustumPSO, let depthTestReadOnlyDSS {
            enc.setRenderPipelineState(frustumPSO)
            enc.setDepthStencilState(depthTestReadOnlyDSS)
            enc.setDepthBias(0, slopeScale: 0, clamp: 0)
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

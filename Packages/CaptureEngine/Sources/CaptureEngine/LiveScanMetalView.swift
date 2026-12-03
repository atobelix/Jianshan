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
/// - Pass 1 (recording only): Real 3D TSDF mesh depth + stencil stamp (`stencil = 1`, color write OFF).
/// - Pass 2 (recording only): Translucent cobalt-blue veil drawn ONLY where `stencil == 0` (unscanned areas).
/// - Pass 3 (recording only): Depth-tested crisp white 3D triangle wireframe hugging scanned real surfaces.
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
    }

    private let stateLock = OSAllocatedUnfairLock(initialState: RenderState())
    private var commandQueue: MTLCommandQueue?
    private var textureCache: CVMetalTextureCache?

    private var cameraPSO: MTLRenderPipelineState?
    private var meshMaskPSO: MTLRenderPipelineState?
    private var veilPSO: MTLRenderPipelineState?
    private var meshWirePSO: MTLRenderPipelineState?

    private var depthDisabledDSS: MTLDepthStencilState?
    private var depthAndStencilStampDSS: MTLDepthStencilState?
    private var stencilEqualZeroDSS: MTLDepthStencilState?
    private var wireframeDepthTestDSS: MTLDepthStencilState?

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

        // Pass 1: Invisible 3D mesh depth + stencil stamp (color write disabled)
        let maskDesc = MTLRenderPipelineDescriptor()
        maskDesc.vertexFunction = lib.makeFunction(name: "live_mesh_vertex")
        maskDesc.fragmentFunction = lib.makeFunction(name: "live_mesh_mask_fragment")
        maskDesc.colorAttachments[0].pixelFormat = colorPixelFormat
        maskDesc.colorAttachments[0].writeMask = []
        maskDesc.depthAttachmentPixelFormat = depthStencilPixelFormat
        maskDesc.stencilAttachmentPixelFormat = depthStencilPixelFormat
        meshMaskPSO = try? device.makeRenderPipelineState(descriptor: maskDesc)

        // Pass 2: Fullscreen blue veil masked by stencil == 0
        let veilDesc = MTLRenderPipelineDescriptor()
        veilDesc.vertexFunction = lib.makeFunction(name: "live_veil_vertex")
        veilDesc.fragmentFunction = lib.makeFunction(name: "live_veil_fragment")
        veilDesc.colorAttachments[0].pixelFormat = colorPixelFormat
        veilDesc.colorAttachments[0].isBlendingEnabled = true
        veilDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        veilDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        veilDesc.depthAttachmentPixelFormat = depthStencilPixelFormat
        veilDesc.stencilAttachmentPixelFormat = depthStencilPixelFormat
        veilPSO = try? device.makeRenderPipelineState(descriptor: veilDesc)

        // Pass 3: Crisp white 3D triangle wireframe edges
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

        let offDss = MTLDepthStencilDescriptor()
        offDss.depthCompareFunction = .always
        offDss.isDepthWriteEnabled = false
        depthDisabledDSS = device.makeDepthStencilState(descriptor: offDss)

        let stampStencil = MTLStencilDescriptor()
        stampStencil.stencilCompareFunction = .always
        stampStencil.stencilFailureOperation = .keep
        stampStencil.depthFailureOperation = .keep
        stampStencil.depthStencilPassOperation = .replace
        stampStencil.readMask = 0xFF
        stampStencil.writeMask = 0xFF
        let stampDss = MTLDepthStencilDescriptor()
        stampDss.depthCompareFunction = .lessEqual
        stampDss.isDepthWriteEnabled = true
        stampDss.frontFaceStencil = stampStencil
        stampDss.backFaceStencil = stampStencil
        depthAndStencilStampDSS = device.makeDepthStencilState(descriptor: stampDss)

        let veilStencil = MTLStencilDescriptor()
        veilStencil.stencilCompareFunction = .equal
        veilStencil.stencilFailureOperation = .keep
        veilStencil.depthFailureOperation = .keep
        veilStencil.depthStencilPassOperation = .keep
        veilStencil.readMask = 0xFF
        veilStencil.writeMask = 0x00
        let veilDss = MTLDepthStencilDescriptor()
        veilDss.depthCompareFunction = .always
        veilDss.isDepthWriteEnabled = false
        veilDss.frontFaceStencil = veilStencil
        veilDss.backFaceStencil = veilStencil
        stencilEqualZeroDSS = device.makeDepthStencilState(descriptor: veilDss)

        let wireDss = MTLDepthStencilDescriptor()
        wireDss.depthCompareFunction = .lessEqual
        wireDss.isDepthWriteEnabled = false
        wireframeDepthTestDSS = device.makeDepthStencilState(descriptor: wireDss)
    }

    public func updateARFrame(_ frame: ARFrame) {
        stateLock.withLock { $0.latestFrame = frame }
    }

    public func setScanningActive(_ active: Bool) {
        stateLock.withLock { $0.isScanningActive = active }
    }

    public func updateLiveMesh(_ data: LiveMeshRenderData?) {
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

    public func updateFrustums(_ transforms: [simd_float4x4]) {}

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
        var meshU = MeshUniforms(viewProjection: projMat * viewMat)

        // Pass 1: Stamp scanned 3D surface into depth buffer + stencil = 1 (color untouched)
        if let fBuf = snapshot.fillBuffer, snapshot.fillVertexCount >= 3,
           let meshMaskPSO, let depthAndStencilStampDSS {
            enc.setRenderPipelineState(meshMaskPSO)
            enc.setDepthStencilState(depthAndStencilStampDSS)
            enc.setStencilReferenceValue(1)
            enc.setDepthBias(0, slopeScale: 0, clamp: 0)
            enc.setVertexBuffer(fBuf, offset: 0, index: 0)
            enc.setVertexBytes(&meshU, length: MemoryLayout<MeshUniforms>.stride, index: 1)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: snapshot.fillVertexCount)
        }

        // Pass 2: Translucent blue veil strictly over unscanned pixels (stencil == 0)
        if let veilPSO, let stencilEqualZeroDSS {
            enc.setRenderPipelineState(veilPSO)
            enc.setDepthStencilState(stencilEqualZeroDSS)
            enc.setStencilReferenceValue(0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }

        // Pass 3: Depth-occluded crisp white 3D wireframe edges on scanned real surfaces
        if let wBuf = snapshot.wireframeBuffer, snapshot.wireframeVertexCount >= 2,
           let meshWirePSO, let wireframeDepthTestDSS {
            enc.setRenderPipelineState(meshWirePSO)
            enc.setDepthStencilState(wireframeDepthTestDSS)
            enc.setDepthBias(-1.5, slopeScale: -1.5, clamp: 0)
            enc.setVertexBuffer(wBuf, offset: 0, index: 0)
            enc.setVertexBytes(&meshU, length: MemoryLayout<MeshUniforms>.stride, index: 1)
            enc.drawPrimitives(type: .line, vertexStart: 0, vertexCount: snapshot.wireframeVertexCount)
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

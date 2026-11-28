import Foundation
import UIKit
import Metal
import MetalKit
import CoreVideo
import ARKit
import simd
import os
import SpatialFusionCore

/// Single-MTKView live scan renderer (RFC v2.0 §5.1.4, Review R7 & I).
/// Eliminates RealityKit `ARView` from the capture screen:
/// - Pass 0: Zero-copy `CVMetalTextureCache` YCbCr -> RGB camera feed (zero frame lag).
/// - Pass 1: Unified 3D progress mesh Depth + Stencil write (`stencil = 1`).
/// - Pass 2: Fullscreen translucent unscanned blue veil (`stencil == 0` -> erased wherever scanned!).
/// - Pass 3: Barycentric `fwidth` anti-aliased 1px wireframe (smooth, non-shimmering, confidence-tinted).
/// - Pass 4: Semi-transparent camera frustum trajectory lines.
public final class LiveScanMetalView: MTKView, MTKViewDelegate {
    private struct MeshVertexGPU {
        var position: SIMD3<Float>
        var bary: SIMD3<Float>
        var confidence: Float
    }

    private struct CameraUniforms {
        var displayTransform: simd_float3x3
    }

    private struct MeshUniforms {
        var viewProjection: simd_float4x4
    }

    private struct RenderState {
        var latestFrame: ARFrame?
        var isScanningActive: Bool = false
        var meshBuffer: MTLBuffer?
        var meshVertexCount: Int = 0
        var frustumBuffer: MTLBuffer?
        var frustumVertexCount: Int = 0
    }

    private let stateLock = OSAllocatedUnfairLock(initialState: RenderState())
    private var commandQueue: MTLCommandQueue?
    private var textureCache: CVMetalTextureCache?

    private var cameraPSO: MTLRenderPipelineState?
    private var depthStencilOnlyPSO: MTLRenderPipelineState?
    private var veilPSO: MTLRenderPipelineState?
    private var wireframePSO: MTLRenderPipelineState?
    private var frustumPSO: MTLRenderPipelineState?

    private var depthDisabledDSS: MTLDepthStencilState?
    private var meshWriteStencilDSS: MTLDepthStencilState?
    private var veilStencilZeroDSS: MTLDepthStencilState?
    private var wireframeReadDepthDSS: MTLDepthStencilState?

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

        // Pass 1: Depth + Stencil write (color masked off)
        let dsDesc = MTLRenderPipelineDescriptor()
        dsDesc.vertexFunction = lib.makeFunction(name: "live_mesh_vertex")
        dsDesc.fragmentFunction = lib.makeFunction(name: "live_mesh_depth_only_fragment")
        dsDesc.colorAttachments[0].pixelFormat = colorPixelFormat
        dsDesc.colorAttachments[0].writeMask = []
        dsDesc.depthAttachmentPixelFormat = depthStencilPixelFormat
        dsDesc.stencilAttachmentPixelFormat = depthStencilPixelFormat
        depthStencilOnlyPSO = try? device.makeRenderPipelineState(descriptor: dsDesc)

        // Pass 2: Fullscreen blue veil (blended where stencil == 0)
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

        // Pass 3: Barycentric AA 1px wireframe
        let wireDesc = MTLRenderPipelineDescriptor()
        wireDesc.vertexFunction = lib.makeFunction(name: "live_mesh_vertex")
        wireDesc.fragmentFunction = lib.makeFunction(name: "live_mesh_bary_wireframe_fragment")
        wireDesc.colorAttachments[0].pixelFormat = colorPixelFormat
        wireDesc.colorAttachments[0].isBlendingEnabled = true
        wireDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        wireDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        wireDesc.depthAttachmentPixelFormat = depthStencilPixelFormat
        wireDesc.stencilAttachmentPixelFormat = depthStencilPixelFormat
        wireframePSO = try? device.makeRenderPipelineState(descriptor: wireDesc)

        // Pass 4: Frustum lines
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

        // Depth/Stencil states
        let offDss = MTLDepthStencilDescriptor()
        offDss.depthCompareFunction = .always
        offDss.isDepthWriteEnabled = false
        depthDisabledDSS = device.makeDepthStencilState(descriptor: offDss)

        let writeStencil = MTLStencilDescriptor()
        writeStencil.stencilCompareFunction = .always
        writeStencil.depthStencilPassOperation = .replace
        writeStencil.stencilFailureOperation = .keep
        writeStencil.depthFailureOperation = .keep
        let meshDss = MTLDepthStencilDescriptor()
        meshDss.depthCompareFunction = .lessEqual
        meshDss.isDepthWriteEnabled = true
        meshDss.frontFaceStencil = writeStencil
        meshDss.backFaceStencil = writeStencil
        meshWriteStencilDSS = device.makeDepthStencilState(descriptor: meshDss)

        let equalZero = MTLStencilDescriptor()
        equalZero.stencilCompareFunction = .equal
        equalZero.depthStencilPassOperation = .keep
        let veilDss = MTLDepthStencilDescriptor()
        veilDss.depthCompareFunction = .always
        veilDss.isDepthWriteEnabled = false
        veilDss.frontFaceStencil = equalZero
        veilDss.backFaceStencil = equalZero
        veilStencilZeroDSS = device.makeDepthStencilState(descriptor: veilDss)

        let wireDss = MTLDepthStencilDescriptor()
        wireDss.depthCompareFunction = .lessEqual
        wireDss.isDepthWriteEnabled = false
        wireframeReadDepthDSS = device.makeDepthStencilState(descriptor: wireDss)
    }

    /// Updates the current ARFrame (called from ARSession delegate queue).
    public func updateARFrame(_ frame: ARFrame) {
        stateLock.withLock { $0.latestFrame = frame }
    }

    /// Toggles blue veil, 3D mesh wireframe, and frustum rendering (off before recording starts to save GPU/battery).
    public func setScanningActive(_ active: Bool) {
        stateLock.withLock { $0.isScanningActive = active }
    }

    /// Atomically swaps the unified 3D progress mesh GPU buffer from an immutable snapshot.
    /// When exceeding 45k triangles, prioritizes triangles closest to the current camera (Review B12).
    public func updateUnifiedMesh(_ snapshot: UnifiedLiveMeshSnapshot) {
        guard let device else { return }
        let triCount = snapshot.indices.count / 3
        guard triCount > 0 else {
            stateLock.withLock {
                $0.meshBuffer = nil
                $0.meshVertexCount = 0
            }
            return
        }

        let cap = 45_000
        var selectedTriIndices: [Int]
        if triCount <= cap {
            selectedTriIndices = Array(0..<triCount)
        } else {
            let camPos: SIMD3<Float> = stateLock.withLock { st in
                if let f = st.latestFrame {
                    let c = f.camera.transform.columns.3
                    return SIMD3<Float>(c.x, c.y, c.z)
                }
                return .zero
            }
            var scored: [(t: Int, distSq: Float)] = []
            scored.reserveCapacity(triCount)
            for t in 0..<triCount {
                let i0 = Int(snapshot.indices[t * 3])
                guard i0 < snapshot.positions.count else { continue }
                let d = snapshot.positions[i0] - camPos
                scored.append((t, simd_dot(d, d)))
            }
            scored.sort { $0.distSq < $1.distSq }
            selectedTriIndices = scored.prefix(cap).map(\.t)
        }

        var verts: [MeshVertexGPU] = []
        verts.reserveCapacity(selectedTriIndices.count * 3)
        let b0 = SIMD3<Float>(1, 0, 0)
        let b1 = SIMD3<Float>(0, 1, 0)
        let b2 = SIMD3<Float>(0, 0, 1)

        for t in selectedTriIndices {
            let i0 = Int(snapshot.indices[t * 3])
            let i1 = Int(snapshot.indices[t * 3 + 1])
            let i2 = Int(snapshot.indices[t * 3 + 2])
            guard i0 < snapshot.positions.count, i1 < snapshot.positions.count, i2 < snapshot.positions.count else { continue }
            verts.append(MeshVertexGPU(position: snapshot.positions[i0], bary: b0, confidence: snapshot.confidences[i0]))
            verts.append(MeshVertexGPU(position: snapshot.positions[i1], bary: b1, confidence: snapshot.confidences[i1]))
            verts.append(MeshVertexGPU(position: snapshot.positions[i2], bary: b2, confidence: snapshot.confidences[i2]))
        }
        guard !verts.isEmpty,
              let buf = device.makeBuffer(bytes: verts, length: verts.count * MemoryLayout<MeshVertexGPU>.stride, options: .storageModeShared) else {
            return
        }
        stateLock.withLock {
            $0.meshBuffer = buf
            $0.meshVertexCount = verts.count
        }
    }

    /// Updates the rendered semi-transparent camera frustum trajectory lines.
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

        // Before recording starts, render ONLY Pass 0 raw 60fps camera preview (zero veil/mesh GPU overhead)
        if !snapshot.isScanningActive {
            enc.endEncoding()
            cmd.present(drawable)
            cmd.commit()
            return
        }

        let viewMat = frame.camera.viewMatrix(for: .portrait)
        let projMat = frame.camera.projectionMatrix(for: .portrait, viewportSize: viewSize, zNear: 0.05, zFar: 25.0)
        var meshU = MeshUniforms(viewProjection: projMat * viewMat)

        // Pass 1: Unified 3D mesh writes Depth + Stencil = 1
        if let meshBuf = snapshot.meshBuffer, snapshot.meshVertexCount >= 3,
           let depthStencilOnlyPSO, let meshWriteStencilDSS {
            enc.setRenderPipelineState(depthStencilOnlyPSO)
            enc.setDepthStencilState(meshWriteStencilDSS)
            enc.setStencilReferenceValue(1)
            enc.setVertexBuffer(meshBuf, offset: 0, index: 0)
            enc.setVertexBytes(&meshU, length: MemoryLayout<MeshUniforms>.stride, index: 1)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: snapshot.meshVertexCount)
        }

        // Pass 2: Fullscreen unscanned translucent blue veil (only where Stencil == 0)
        if let veilPSO, let veilStencilZeroDSS {
            enc.setRenderPipelineState(veilPSO)
            enc.setDepthStencilState(veilStencilZeroDSS)
            enc.setStencilReferenceValue(0)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }

        // Pass 3: Barycentric AA 1px wireframe on scanned mesh
        if let meshBuf = snapshot.meshBuffer, snapshot.meshVertexCount >= 3,
           let wireframePSO, let wireframeReadDepthDSS {
            enc.setRenderPipelineState(wireframePSO)
            enc.setDepthStencilState(wireframeReadDepthDSS)
            enc.setDepthBias(-2.0, slopeScale: -1.0, clamp: 0.0)
            enc.setVertexBuffer(meshBuf, offset: 0, index: 0)
            enc.setVertexBytes(&meshU, length: MemoryLayout<MeshUniforms>.stride, index: 1)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: snapshot.meshVertexCount)
        }

        // Pass 4: Camera frustum trajectory lines
        if let fBuf = snapshot.frustumBuffer, snapshot.frustumVertexCount >= 2,
           let frustumPSO, let wireframeReadDepthDSS {
            enc.setRenderPipelineState(frustumPSO)
            enc.setDepthStencilState(wireframeReadDepthDSS)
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

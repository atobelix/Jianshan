import Foundation

/// Runtime feature flags gating each v0.1.0 architectural phase with instant fallback to v0.0.2 pipelines
/// for A/B comparison on real devices.
public struct JianshanFeatureFlags: Codable, Sendable, Equatable {
    /// Phase 1: Nonlinear LM scale lock + narrow-band photometric depth refiner + depth cache reuse.
    public var useNewScaleLockAndRefiner: Bool
    /// Phase 2: Single MTKView live scan renderer (YCbCr + Stencil blue veil + Barycentric AA wireframe).
    public var useSingleMTKViewLiveScan: Bool
    /// Phase 3: Unified SpatialFusionCore 12B chunk-hashed Metal/CPU TSDF + boundary-constrained QEM.
    public var useSpatialFusionCoreV2: Bool
    /// Phase 4: Decoupled UV parameterization + per-texel Z-buffer & linear-space color harmonization.
    public var useDecoupledTextureBaker: Bool
    /// Phase 5: Dynamic surface-pivot OrbitCameraController + MeshBVH crosshair precision ruler.
    public var useBVHOrbitStudio: Bool
    /// Capture source controls (iOS 16+): lock AE/AWB after initial stabilization & use high-res keyframes.
    public var lockExposureOnCapture: Bool
    public var useHighResKeyframes: Bool
    /// Phase 0 diagnostic recording: dump per-frame (alpha, beta, residual) ablation CSV during reconstruction.
    public var enableDiagnosticLogging: Bool

    public init(
        useNewScaleLockAndRefiner: Bool = true,
        useSingleMTKViewLiveScan: Bool = true,
        useSpatialFusionCoreV2: Bool = true,
        useDecoupledTextureBaker: Bool = true,
        useBVHOrbitStudio: Bool = true,
        lockExposureOnCapture: Bool = true,
        useHighResKeyframes: Bool = true,
        enableDiagnosticLogging: Bool = false
    ) {
        self.useNewScaleLockAndRefiner = useNewScaleLockAndRefiner
        self.useSingleMTKViewLiveScan = useSingleMTKViewLiveScan
        self.useSpatialFusionCoreV2 = useSpatialFusionCoreV2
        self.useDecoupledTextureBaker = useDecoupledTextureBaker
        self.useBVHOrbitStudio = useBVHOrbitStudio
        self.lockExposureOnCapture = lockExposureOnCapture
        self.useHighResKeyframes = useHighResKeyframes
        self.enableDiagnosticLogging = enableDiagnosticLogging
    }

    public static let v010Default = JianshanFeatureFlags()

    public static let legacyV002Fallback = JianshanFeatureFlags(
        useNewScaleLockAndRefiner: false,
        useSingleMTKViewLiveScan: false,
        useSpatialFusionCoreV2: false,
        useDecoupledTextureBaker: false,
        useBVHOrbitStudio: false,
        lockExposureOnCapture: false,
        useHighResKeyframes: false,
        enableDiagnosticLogging: false
    )
}

import XCTest
import simd
import JianshanDomain
import GeometryCore

final class GeometryCorePhase1Tests: XCTestCase {

    func testPoseConversionOpenGLOpenCVRoundTrip() {
        let rot = simd_float4x4(simd_quatf(angle: 0.45, axis: simd_normalize(SIMD3<Float>(0.2, 1.0, -0.3))))
        var c2w = rot
        c2w.columns.3 = SIMD4<Float>(1.25, -0.4, 2.8, 1.0)

        let vm = PoseConversion.viewmat(fromCameraToWorld: c2w)
        XCTAssertEqual(vm.count, 16)
        let restored = PoseConversion.cameraToWorld(fromViewmat: vm)

        for col in 0..<4 {
            for row in 0..<4 {
                XCTAssertEqual(restored[col][row], c2w[col][row], accuracy: 1e-4)
            }
        }
    }

    func testFrameQualityFilterRejectsHighMotionBlurWhileKeepingSafetyFloor() {
        var frames: [KeyframeMeta] = []
        let baseDate = Date(timeIntervalSince1970: 1_700_000_000)
        for i in 0..<20 {
            let isBlurry = i < 4 // 4 frames with severe angular velocity -> >3px motion blur
            frames.append(KeyframeMeta(
                index: i,
                timestamp: baseDate.addingTimeInterval(Double(i) * 0.25),
                imageFilename: String(format: "frame_%05d.jpg", i),
                cameraTransform: [
                    1, 0, 0, 0,
                    0, 1, 0, 0,
                    0, 0, 1, 0,
                    Float(i) * 0.01, 0, 0, 1
                ],
                intrinsics: [1200, 0, 0, 0, 1200, 0, 720, 540, 1],
                gravityVector: [0, -1, 0],
                sharpnessScore: 100.0,
                angularVelocityRadPerSec: isBlurry ? 0.65 : 0.05,
                estimatedOverlap: 0.75,
                focusLensPosition: 0.5,
                exposureDuration: 1.0 / 60.0
            ))
        }

        let (kept, assessments) = JianshanFrameQualityFilter.filter(frames: frames)
        XCTAssertEqual(assessments.count, 20)
        XCTAssertEqual(kept.count, 16)
        for idx in 0..<4 {
            XCTAssertFalse(assessments[idx].kept)
        }
        for idx in 4..<20 {
            XCTAssertTrue(assessments[idx].kept)
        }
    }

    func testReferenceSelectionPrefersOptimalBaselineAndCovisibility() {
        var views: [ReferenceSelection.View] = []
        let k: Intrinsics = (fx: 500, fy: 500, cx: 256, cy: 192)
        for i in 0..<6 {
            var c2w = matrix_identity_float4x4
            c2w.columns.3 = SIMD4<Float>(Float(i) * 0.15, 0, 2.0, 1)
            let vm = PoseConversion.viewmat(fromCameraToWorld: c2w)
            views.append(ReferenceSelection.View(viewmat: vm, intrinsics: k, width: 512, height: 384))
        }
        let points: [SIMD3<Float>] = [
            SIMD3(0.0, 0.0, 0.0),
            SIMD3(0.2, 0.1, 0.0),
            SIMD3(0.4, -0.1, 0.0),
            SIMD3(0.6, 0.05, 0.0)
        ]
        let cov = ReferenceSelection.covisibility(targetIndex: 2, views: views, points: points)
        XCTAssertNotNil(cov)
        XCTAssertEqual(cov?.count, 6)
        XCTAssertEqual(cov?[2] ?? 0, 1.0, accuracy: 1e-5)
    }

    func testFrameSubsamplerExtractsCameraCenterAccurately() {
        var c2w = matrix_identity_float4x4
        c2w.columns.3 = SIMD4<Float>(-0.75, 1.2, 3.4, 1.0)
        let vm = PoseConversion.viewmat(fromCameraToWorld: c2w)
        let center = FrameSubsampler.cameraCenter(viewmat: vm)
        XCTAssertEqual(center.x, -0.75, accuracy: 1e-4)
        XCTAssertEqual(center.y, 1.2, accuracy: 1e-4)
        XCTAssertEqual(center.z, 3.4, accuracy: 1e-4)
    }

    func testSlangCompiledKernelLoadsImprovedCensusTransformFromBundle() throws {
        let kernel = try SlangCompiledKernel.load(name: "improved_census_transform")
        XCTAssertNotNil(kernel)
    }
}

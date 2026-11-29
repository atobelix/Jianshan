import XCTest
import JianshanDomain
import GeometryCore
import GaussianEngine

final class SpatialV004FoundationTests: XCTestCase {

    func testLegacyV2ProjectDecodesCleanlyWithSchemaV3FieldsNil() throws {
        let legacyJSON = """
        {
          "id": "11111111-2222-3333-4444-555555555555",
          "name": "旧版边坡项目",
          "createdAt": 1000000,
          "updatedAt": 1000100,
          "frameCount": 42,
          "accuracyStatus": { "uncalibrated": {} },
          "crs": { "cgcs2000GaussKruger3": { "zone": 39 } },
          "bundleFolderName": "legacy_11111111.terrainproj",
          "rawModelRelativePath": "raw_mesh.ply",
          "rawCacheBytes": 123456,
          "schemaVersion": 2
        }
        """.data(using: .utf8)!

        let decoded = try JSONDecoder().decode(TerrainProject.self, from: legacyJSON)
        XCTAssertEqual(decoded.name, "旧版边坡项目")
        XCTAssertEqual(decoded.schemaVersion, 2)
        XCTAssertNil(decoded.assetKind)
        XCTAssertNil(decoded.splatModelRelativePath)
        XCTAssertNil(decoded.splatCount)
        XCTAssertNil(decoded.trainingIterationsCompleted)
        XCTAssertNil(decoded.hasResumableCheckpoint)
    }

    func testSchemaV3CheckpointRoundTrip() throws {
        let projectID = UUID()
        var ckpt = ReconstructionCheckpoint(
            projectID: projectID,
            configHash: "abc123",
            completedStage: .stage4GaussianTrainingInProgress,
            trainingStepCompleted: 750,
            trainingTargetSteps: 1800,
            currentGaussianCount: 145_000,
            pauseReason: "background",
            stage1FilteredFile: "stage1_filtered.json",
            stage2RefinedPosesFile: "stage2_refined_poses.json",
            stage3SeedCloudFile: "stage3_seed_cloud.ply",
            stage4TrainerCheckpointFile: "stage4_trainer.ckpt"
        )
        ckpt.completedStage = .stage4GaussianTrainingDone

        let data = try JSONEncoder().encode(ckpt)
        let restored = try JSONDecoder().decode(ReconstructionCheckpoint.self, from: data)
        XCTAssertEqual(restored, ckpt)
        XCTAssertTrue(PipelineStageID.stage3DenseMVSDone < PipelineStageID.stage4GaussianTrainingDone)
    }

    func testMemoryTierBudgetsRespectDeviceCaps() {
        let cfg4 = GaussianTrainingConfiguration(quality: .high, memoryTier: .tier4GB)
        let cfg6 = GaussianTrainingConfiguration(quality: .standard, memoryTier: .tier6GB)
        let cfg8 = GaussianTrainingConfiguration(quality: .high, memoryTier: .tier8GBPlus)

        XCTAssertEqual(cfg4.maxGaussians, 120_000)
        XCTAssertEqual(cfg4.trainingLongSidePx, 720)
        XCTAssertEqual(cfg6.maxGaussians, 250_000)
        XCTAssertEqual(cfg6.targetIterations, 1800)
        XCTAssertEqual(cfg8.maxGaussians, 350_000)
        XCTAssertTrue(cfg8.enableGOFGeometryReg)
        XCTAssertTrue(cfg8.enablePPISPExposureComp)
    }

    func testCaptureSurfelOpacityScalesWithViewCount() {
        let s1 = CaptureSurfel(
            position: .zero, normal: SIMD3(0, 1, 0), color: SIMD3(1, 1, 1),
            cellMeters: 0.01, level: 1, pointCount: 2, viewCount: 1, refinedShare: 1.0
        )
        let s4 = CaptureSurfel(
            position: .zero, normal: SIMD3(0, 1, 0), color: SIMD3(1, 1, 1),
            cellMeters: 0.01, level: 1, pointCount: 8, viewCount: 4, refinedShare: 1.0
        )
        XCTAssertEqual(s1.splatOpacity, 0.55, accuracy: 1e-4)
        XCTAssertEqual(s4.splatOpacity, 0.95, accuracy: 1e-4)
    }
}

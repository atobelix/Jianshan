import Foundation

public struct GeoreferenceTerrainUseCase: Sendable {
    private let geodesySolver: any GeodesySolver
    private let projectStore: any ProjectStore

    public init(geodesySolver: any GeodesySolver, projectStore: any ProjectStore) {
        self.geodesySolver = geodesySolver
        self.projectStore = projectStore
    }

    /// Converts geodetic coordinates to projected engineering coordinates (E, N, H_ortho)
    /// and solves the Umeyama 7-parameter similarity transform with RMSE evaluation.
    public func execute(
        project: TerrainProject,
        controlPoints: [ControlPoint]
    ) async throws -> (TerrainProject, CalibrationRecord) {
        var resolvedPoints = controlPoints

        for idx in resolvedPoints.indices {
            if let geodetic = resolvedPoints[idx].geodetic {
                let geoid = geodesySolver.geoidUndulation(
                    latitude: geodetic.latitude,
                    longitude: geodetic.longitude
                )
                let projected = try geodesySolver.project(geodetic: geodetic, to: project.crs)
                resolvedPoints[idx].geoidUndulation = geoid.undulationMeters
                resolvedPoints[idx].projected = projected
            }
        }

        let transform = try geodesySolver.solveUmeyama(controlPoints: resolvedPoints)

        for idx in resolvedPoints.indices {
            let pid = resolvedPoints[idx].id
            resolvedPoints[idx].residualMeters = transform.perPointResiduals[pid]
        }

        let record = CalibrationRecord(
            controlPoints: resolvedPoints,
            transform: transform,
            crs: project.crs,
            updatedAt: Date()
        )
        try await projectStore.saveCalibration(record, for: project)

        var updatedProject = project
        updatedProject.accuracyStatus = .absoluteElevation(rmseMeters: transform.rmseMeters)
        let heights = resolvedPoints.compactMap { $0.projected?.orthometricHeight }
        if let minH = heights.min(), let maxH = heights.max() {
            updatedProject.elevationMin = minH
            updatedProject.elevationMax = maxH
        }
        updatedProject.updatedAt = Date()
        try await projectStore.saveProject(updatedProject)

        return (updatedProject, record)
    }
}

public struct ReconstructTerrainUseCase: Sendable {
    private let reconstructor: any TerrainReconstructor
    private let projectStore: any ProjectStore

    public init(reconstructor: any TerrainReconstructor, projectStore: any ProjectStore) {
        self.reconstructor = reconstructor
        self.projectStore = projectStore
    }

    public func execute(
        project: TerrainProject,
        quality: ReconstructionQuality
    ) async -> AsyncThrowingStream<ReconstructionProgress, Error> {
        let framesURL = await projectStore.framesDirectoryURL(for: project)
        let bundleURL = await projectStore.projectBundleURL(for: project)
        let outputURL = bundleURL
            .appendingPathComponent("reconstruction", isDirectory: true)
            .appendingPathComponent("model_raw.usdz")
        return reconstructor.reconstruct(
            inputFramesDirectory: framesURL,
            outputModelURL: outputURL,
            quality: quality
        )
    }

    public func cancel() async {
        await reconstructor.cancel()
    }
}

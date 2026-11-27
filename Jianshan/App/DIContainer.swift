import Foundation
import JianshanDomain
import ProjectStorage
import GeodesyEngine
import ReconstructionEngine
import RTKBridge

@MainActor
public final class DIContainer {
    public let configuration: AppConfiguration
    public let projectStore: any ProjectStore
    public let geodesySolver: any GeodesySolver
    public let reconstructor: any TerrainReconstructor
    public let exporters: TerrainExporters
    public let gnssSource: any GNSSDataSource

    public var georeferenceUseCase: GeoreferenceTerrainUseCase {
        GeoreferenceTerrainUseCase(geodesySolver: geodesySolver, projectStore: projectStore)
    }

    public var reconstructUseCase: ReconstructTerrainUseCase {
        ReconstructTerrainUseCase(reconstructor: reconstructor, projectStore: projectStore)
    }

    public init(configuration: AppConfiguration = .default) {
        self.configuration = configuration
        self.projectStore = TerrainProjectBundleStore()

        let geoidURL = Bundle.main.url(forResource: "egm2008_sample", withExtension: "json")
        self.geodesySolver = GeodesyEngineService(geoidGridURL: geoidURL)
        self.reconstructor = ObjectCaptureReconstructor()
        self.exporters = TerrainExporters()

        if let nmeaURL = Bundle.main.url(forResource: "sample_rtk", withExtension: "nmea"),
           let nmeaText = try? String(contentsOf: nmeaURL, encoding: .utf8) {
            self.gnssSource = MockNMEASource(nmeaText: nmeaText)
        } else {
            self.gnssSource = ManualInputSource()
        }
    }
}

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
    public let exporters: TerrainExporters
    public let meshIO = TerrainMeshIO()
    public let indexSynchronizer = ProjectIndexSynchronizer()

    public init(configuration: AppConfiguration? = nil) {
        self.configuration = configuration ?? AppConfiguration()
        self.projectStore = TerrainProjectBundleStore()

        let geoidURL = Bundle.main.url(forResource: "egm2008_sample", withExtension: "json")
        self.geodesySolver = GeodesyEngineService(geoidGridURL: geoidURL)
        self.exporters = TerrainExporters()
    }

    public var activeReconstructor: any TerrainReconstructor {
        if configuration.enableCloudCOLMAP,
           let url = URL(string: configuration.cloudCOLMAPEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)),
           url.scheme == "http" || url.scheme == "https" {
            return CloudCOLMAPReconstructor(endpointURL: url)
        }
        return SpatialReconstructionPipeline()
    }

    public func makeGNSSSource() -> any GNSSDataSource {
        switch configuration.gnssSourceKind {
        case .manual:
            return ManualInputSource()
        case .mockNMEA:
            if let nmeaURL = Bundle.main.url(forResource: "sample_rtk", withExtension: "nmea"),
               let nmeaText = try? String(contentsOf: nmeaURL, encoding: .utf8) {
                return MockNMEASource(nmeaText: nmeaText)
            }
            return ManualInputSource()
        case .bleRTK:
            return BLENMEASource()
        case .tcpRTK:
            return TCPNMEASource(host: configuration.tcpHost, port: configuration.tcpPort)
        }
    }

    public var georeferenceUseCase: GeoreferenceTerrainUseCase {
        GeoreferenceTerrainUseCase(geodesySolver: geodesySolver, projectStore: projectStore)
    }

    public var reconstructUseCase: ReconstructTerrainUseCase {
        ReconstructTerrainUseCase(reconstructor: activeReconstructor, projectStore: projectStore)
    }
}

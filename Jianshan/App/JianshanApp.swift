import SwiftUI
import SwiftData
import ProjectStorage
import ReconstructionEngine

@main
struct JianshanApp: App {
    @State private var container = DIContainer()

    init() {
        ObjectCaptureReconstructor.registerBackgroundTask()
    }

    var body: some Scene {
        WindowGroup {
            ProjectHubView(container: container)
                .preferredColorScheme(.dark)
        }
        .modelContainer(for: TerrainProjectIndex.self)
    }
}

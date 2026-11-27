import SwiftUI
import SwiftData
import ProjectStorage
import ReconstructionEngine

@main
struct JianshanApp: App {
    @State private var container = DIContainer()

    init() {
        ObjectCaptureReconstructor.registerBackgroundTask {
            // Background processing hook for iOS BGProcessingTask
        }
    }

    var body: some Scene {
        WindowGroup {
            ProjectHubView(container: container)
                .preferredColorScheme(.dark)
        }
        .modelContainer(for: TerrainProjectIndex.self)
    }
}

// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "RenderingEngine",
    platforms: [
        .iOS(.v17)
    ],
    products: [
        .library(name: "RenderingEngine", targets: ["RenderingEngine"])
    ],
    dependencies: [
        .package(path: "../JianshanDomain"),
        .package(path: "../ProjectStorage"),
        .package(path: "../SpatialFusionCore")
    ],
    targets: [
        .target(
            name: "RenderingEngine",
            dependencies: ["JianshanDomain", "ProjectStorage", "SpatialFusionCore"],
            path: "Sources/RenderingEngine"
        )
    ]
)

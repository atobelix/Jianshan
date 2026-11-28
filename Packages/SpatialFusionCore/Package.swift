// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "SpatialFusionCore",
    platforms: [
        .iOS(.v17)
    ],
    products: [
        .library(name: "SpatialFusionCore", targets: ["SpatialFusionCore"])
    ],
    dependencies: [
        .package(path: "../JianshanDomain")
    ],
    targets: [
        .target(
            name: "SpatialFusionCore",
            dependencies: ["JianshanDomain"],
            path: "Sources/SpatialFusionCore"
        )
    ]
)

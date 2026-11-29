// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "CaptureEngine",
    platforms: [
        .iOS(.v18)
    ],
    products: [
        .library(name: "CaptureEngine", targets: ["CaptureEngine"])
    ],
    dependencies: [
        .package(path: "../JianshanDomain"),
        .package(path: "../GeodesyEngine"),
        .package(path: "../SpatialFusionCore")
    ],
    targets: [
        .target(
            name: "CaptureEngine",
            dependencies: [
                "JianshanDomain",
                "GeodesyEngine",
                "SpatialFusionCore"
            ],
            path: "Sources/CaptureEngine"
        )
    ],
    swiftLanguageModes: [.v5]
)

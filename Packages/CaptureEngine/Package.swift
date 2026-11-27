// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "CaptureEngine",
    platforms: [
        .iOS(.v17)
    ],
    products: [
        .library(name: "CaptureEngine", targets: ["CaptureEngine"])
    ],
    dependencies: [
        .package(path: "../JianshanDomain"),
        .package(path: "../GeodesyEngine")
    ],
    targets: [
        .target(
            name: "CaptureEngine",
            dependencies: ["JianshanDomain", "GeodesyEngine"],
            path: "Sources/CaptureEngine"
        )
    ]
)

// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "RenderingEngine",
    platforms: [
        .iOS(.v18)
    ],
    products: [
        .library(name: "RenderingEngine", targets: ["RenderingEngine"])
    ],
    dependencies: [
        .package(path: "../JianshanDomain"),
        .package(path: "../ProjectStorage"),
        .package(path: "../SpatialFusionCore"),
        .package(path: "../../Vendor/MetalSplatter")
    ],
    targets: [
        .target(
            name: "RenderingEngine",
            dependencies: [
                "JianshanDomain",
                "ProjectStorage",
                "SpatialFusionCore",
                .product(name: "MetalSplatter", package: "MetalSplatter"),
                .product(name: "SplatIO", package: "MetalSplatter")
            ],
            path: "Sources/RenderingEngine"
        )
    ],
    swiftLanguageModes: [.v5]
)

// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "ReconstructionEngine",
    platforms: [
        .iOS(.v18)
    ],
    products: [
        .library(name: "ReconstructionEngine", targets: ["ReconstructionEngine"])
    ],
    dependencies: [
        .package(path: "../JianshanDomain"),
        .package(path: "../ProjectStorage"),
        .package(path: "../SpatialFusionCore"),
        .package(path: "../DepthKit"),
        .package(path: "../GeometryCore"),
        .package(path: "../GaussianEngine")
    ],
    targets: [
        .target(
            name: "ReconstructionEngine",
            dependencies: [
                "JianshanDomain",
                "ProjectStorage",
                "SpatialFusionCore",
                "DepthKit",
                "GeometryCore",
                "GaussianEngine"
            ],
            path: "Sources/ReconstructionEngine",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK")
            ]
        )
    ],
    swiftLanguageModes: [.v5]
)

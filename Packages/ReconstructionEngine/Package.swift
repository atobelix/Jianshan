// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "ReconstructionEngine",
    platforms: [
        .iOS(.v17)
    ],
    products: [
        .library(name: "ReconstructionEngine", targets: ["ReconstructionEngine"])
    ],
    dependencies: [
        .package(path: "../JianshanDomain"),
        .package(path: "../ProjectStorage"),
        .package(path: "../SpatialFusionCore"),
        .package(path: "../DepthKit")
    ],
    targets: [
        .target(
            name: "ReconstructionEngine",
            dependencies: [
                "JianshanDomain",
                "ProjectStorage",
                "SpatialFusionCore",
                "DepthKit"
            ],
            path: "Sources/ReconstructionEngine",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK")
            ]
        )
    ]
)

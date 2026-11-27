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
        .package(path: "../JianshanDomain")
    ],
    targets: [
        .target(
            name: "ReconstructionEngine",
            dependencies: ["JianshanDomain"],
            path: "Sources/ReconstructionEngine"
        )
    ]
)

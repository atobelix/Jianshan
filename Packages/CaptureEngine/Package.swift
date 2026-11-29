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
        .package(path: "../GeometryCore"),
        .package(path: "../SpatialFusionCore"),
        .package(url: "https://github.com/ml-explore/mlx-swift", "0.30.0"..<"0.31.5")
    ],
    targets: [
        .target(
            name: "CaptureEngine",
            dependencies: [
                "JianshanDomain",
                "GeodesyEngine",
                "GeometryCore",
                "SpatialFusionCore",
                .product(name: "MLX", package: "mlx-swift")
            ],
            path: "Sources/CaptureEngine"
        )
    ],
    swiftLanguageModes: [.v5]
)

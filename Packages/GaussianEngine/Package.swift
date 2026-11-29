// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "GaussianEngine",
    platforms: [
        .iOS(.v18),
        .macOS(.v15)
    ],
    products: [
        .library(name: "GaussianEngine", targets: ["GaussianEngine"])
    ],
    dependencies: [
        .package(path: "../JianshanDomain"),
        .package(path: "../GeometryCore"),
        .package(url: "https://github.com/ml-explore/mlx-swift", "0.30.0"..<"0.31.5"),
        .package(url: "https://github.com/scier/spz-swift.git", from: "2.1.0")
    ],
    targets: [
        .target(
            name: "GaussianEngine",
            dependencies: [
                "JianshanDomain",
                "GeometryCore",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXLinalg", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "spz", package: "spz-swift")
            ],
            path: "Sources/GaussianEngine",
            resources: [
                .copy("Resources/Slang")
            ]
        )
    ],
    swiftLanguageModes: [.v6]
)

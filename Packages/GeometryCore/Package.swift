// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "GeometryCore",
    platforms: [
        .iOS(.v18),
        .macOS(.v15)
    ],
    products: [
        .library(name: "GeometryCore", targets: ["GeometryCore"])
    ],
    dependencies: [
        .package(path: "../JianshanDomain"),
        .package(url: "https://github.com/ml-explore/mlx-swift", "0.30.0"..<"0.31.5")
    ],
    targets: [
        .target(
            name: "GeometryCore",
            dependencies: [
                "JianshanDomain",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXLinalg", package: "mlx-swift")
            ],
            path: "Sources/GeometryCore",
            resources: [
                .copy("Resources/Slang")
            ],
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK")
            ]
        )
    ],
    swiftLanguageModes: [.v6]
)

// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "GeodesyEngine",
    platforms: [
        .iOS(.v17),
        .macOS(.v14)
    ],
    products: [
        .library(name: "GeodesyEngine", targets: ["GeodesyEngine"])
    ],
    dependencies: [
        .package(path: "../JianshanDomain")
    ],
    targets: [
        .target(
            name: "GeodesyEngine",
            dependencies: ["JianshanDomain"],
            path: "Sources/GeodesyEngine",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK")
            ]
        )
    ]
)

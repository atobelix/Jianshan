// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "DepthKit",
    platforms: [
        .iOS(.v17)
    ],
    products: [
        .library(name: "DepthKit", targets: ["DepthKit"])
    ],
    dependencies: [
        .package(path: "../JianshanDomain")
    ],
    targets: [
        .target(
            name: "DepthKit",
            dependencies: ["JianshanDomain"],
            path: "Sources/DepthKit",
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK")
            ]
        )
    ]
)

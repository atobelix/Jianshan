// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "ProjectStorage",
    platforms: [
        .iOS(.v17),
        .macOS(.v14)
    ],
    products: [
        .library(name: "ProjectStorage", targets: ["ProjectStorage"])
    ],
    dependencies: [
        .package(path: "../JianshanDomain")
    ],
    targets: [
        .target(
            name: "ProjectStorage",
            dependencies: ["JianshanDomain"],
            path: "Sources/ProjectStorage"
        )
    ]
)

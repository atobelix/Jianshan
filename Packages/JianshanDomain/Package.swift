// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "JianshanDomain",
    platforms: [
        .iOS(.v17),
        .macOS(.v14)
    ],
    products: [
        .library(name: "JianshanDomain", targets: ["JianshanDomain"])
    ],
    targets: [
        .target(
            name: "JianshanDomain",
            path: "Sources/JianshanDomain"
        )
    ]
)

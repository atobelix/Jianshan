// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "RTKBridge",
    platforms: [
        .iOS(.v17),
        .macOS(.v14)
    ],
    products: [
        .library(name: "RTKBridge", targets: ["RTKBridge"])
    ],
    dependencies: [
        .package(path: "../JianshanDomain")
    ],
    targets: [
        .target(
            name: "RTKBridge",
            dependencies: ["JianshanDomain"],
            path: "Sources/RTKBridge"
        )
    ]
)

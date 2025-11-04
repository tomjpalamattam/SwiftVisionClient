// swift-tools-version:5.7
import PackageDescription

let package = Package(
    name: "SwiftVisionClient",
    platforms: [
        .macOS(.v12)
    ],
    products: [
        .executable(name: "SwiftVisionClient", targets: ["SwiftVisionClient"]),
    ],
    dependencies: [],
    targets: [
        .executableTarget(
            name: "SwiftVisionClient",
            dependencies: []),
        .testTarget(
            name: "SwiftVisionClientTests",
            dependencies: ["SwiftVisionClient"]),
    ]
)

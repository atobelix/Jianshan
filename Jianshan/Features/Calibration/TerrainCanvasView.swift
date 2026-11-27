import SwiftUI
import RealityKit
import UIKit
import RenderingEngine

/// Fullscreen 3D interactive RealityKit canvas supporting:
/// - Single-finger drag: orbit rotation
/// - Two-finger pinch: zoom
/// - Two-finger drag: pan
/// - Tap: raycast elevation probe / GCP placement / scale-bar picking
struct TerrainCanvasView: UIViewRepresentable {
    let controller: TerrainSceneController
    let onTap: (CGPoint) -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(controller: controller, onTap: onTap)
    }

    func makeUIView(context: Context) -> ARView {
        let view = ARView(frame: .zero, cameraMode: .nonAR, automaticallyConfigureSession: false)
        controller.attach(to: view)

        let tap = UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handleTap(_:)))
        let orbitPan = UIPanGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handleOrbit(_:)))
        orbitPan.minimumNumberOfTouches = 1
        orbitPan.maximumNumberOfTouches = 1

        let movePan = UIPanGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handlePan(_:)))
        movePan.minimumNumberOfTouches = 2
        movePan.maximumNumberOfTouches = 2

        let pinch = UIPinchGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handlePinch(_:)))

        view.addGestureRecognizer(tap)
        view.addGestureRecognizer(orbitPan)
        view.addGestureRecognizer(movePan)
        view.addGestureRecognizer(pinch)
        return view
    }

    func updateUIView(_ uiView: ARView, context: Context) {}

    final class Coordinator: NSObject {
        let controller: TerrainSceneController
        let onTap: (CGPoint) -> Void

        init(controller: TerrainSceneController, onTap: @escaping (CGPoint) -> Void) {
            self.controller = controller
            self.onTap = onTap
        }

        @MainActor @objc func handleTap(_ gesture: UITapGestureRecognizer) {
            guard let view = gesture.view else { return }
            onTap(gesture.location(in: view))
        }

        @MainActor @objc func handleOrbit(_ gesture: UIPanGestureRecognizer) {
            guard let view = gesture.view else { return }
            let delta = gesture.translation(in: view)
            controller.orbit(deltaX: Float(delta.x), deltaY: Float(delta.y))
            gesture.setTranslation(.zero, in: view)
        }

        @MainActor @objc func handlePan(_ gesture: UIPanGestureRecognizer) {
            guard let view = gesture.view else { return }
            let delta = gesture.translation(in: view)
            controller.pan(deltaX: Float(delta.x), deltaY: Float(delta.y))
            gesture.setTranslation(.zero, in: view)
        }

        @MainActor @objc func handlePinch(_ gesture: UIPinchGestureRecognizer) {
            controller.zoom(scaleFactor: Float(gesture.scale))
            gesture.scale = 1.0
        }
    }
}

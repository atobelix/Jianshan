import SwiftUI
import MetalKit
import UIKit
import RenderingEngine

/// Fullscreen 3D Gaussian Splatting viewport backed by MetalSplatter (MIT).
/// Shares `TerrainSceneController`'s `OrbitCameraController` & `MeshBVH` so camera gestures
/// and tap/crosshair 3D measurements behave identically to the mesh viewport.
struct GaussianCanvasView: UIViewRepresentable {
    let controller: GaussianViewportController
    let sceneController: TerrainSceneController
    let onTap: (CGPoint, CGSize) -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(controller: controller, sceneController: sceneController, onTap: onTap)
    }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero)
        controller.attach(to: view)

        let doubleTap = UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handleDoubleTap(_:)))
        doubleTap.numberOfTapsRequired = 2

        let tap = UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handleTap(_:)))
        tap.require(toFail: doubleTap)

        let orbitPan = UIPanGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handleOrbit(_:)))
        orbitPan.minimumNumberOfTouches = 1
        orbitPan.maximumNumberOfTouches = 1

        let movePan = UIPanGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handlePan(_:)))
        movePan.minimumNumberOfTouches = 2
        movePan.maximumNumberOfTouches = 2
        movePan.delegate = context.coordinator

        let pinch = UIPinchGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handlePinch(_:)))
        pinch.delegate = context.coordinator

        view.addGestureRecognizer(doubleTap)
        view.addGestureRecognizer(tap)
        view.addGestureRecognizer(orbitPan)
        view.addGestureRecognizer(movePan)
        view.addGestureRecognizer(pinch)
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        sceneController.updateViewportSize(uiView.bounds.size)
    }

    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        let controller: GaussianViewportController
        let sceneController: TerrainSceneController
        let onTap: (CGPoint, CGSize) -> Void

        init(
            controller: GaussianViewportController,
            sceneController: TerrainSceneController,
            onTap: @escaping (CGPoint, CGSize) -> Void
        ) {
            self.controller = controller
            self.sceneController = sceneController
            self.onTap = onTap
        }

        func gestureRecognizer(
            _ gestureRecognizer: UIGestureRecognizer,
            shouldRecognizeSimultaneouslyWith otherGestureRecognizer: UIGestureRecognizer
        ) -> Bool {
            (gestureRecognizer is UIPinchGestureRecognizer && otherGestureRecognizer is UIPanGestureRecognizer) ||
            (gestureRecognizer is UIPanGestureRecognizer && otherGestureRecognizer is UIPinchGestureRecognizer)
        }

        @MainActor @objc func handleTap(_ gesture: UITapGestureRecognizer) {
            guard let view = gesture.view else { return }
            sceneController.updateViewportSize(view.bounds.size)
            onTap(gesture.location(in: view), view.bounds.size)
        }

        @MainActor @objc func handleDoubleTap(_ gesture: UITapGestureRecognizer) {
            sceneController.resetCamera()
            controller.wakeRenderer()
        }

        @MainActor @objc func handleOrbit(_ gesture: UIPanGestureRecognizer) {
            guard let view = gesture.view else { return }
            switch gesture.state {
            case .began:
                sceneController.beginOrbit(viewportSize: view.bounds.size)
                controller.wakeRenderer()
            case .changed:
                let delta = gesture.translation(in: view)
                sceneController.orbit(deltaX: Float(delta.x), deltaY: Float(delta.y))
                gesture.setTranslation(.zero, in: view)
                controller.wakeRenderer()
            case .ended, .cancelled:
                let v = gesture.velocity(in: view)
                sceneController.endOrbit(velocityX: Float(v.x), velocityY: Float(v.y))
                controller.wakeRenderer()
            default:
                break
            }
        }

        @MainActor @objc func handlePan(_ gesture: UIPanGestureRecognizer) {
            guard let view = gesture.view, gesture.numberOfTouches == 2 else { return }
            let delta = gesture.translation(in: view)
            sceneController.pan(deltaX: Float(delta.x), deltaY: Float(delta.y), viewportHeight: Float(view.bounds.height))
            gesture.setTranslation(.zero, in: view)
            controller.wakeRenderer()
        }

        @MainActor @objc func handlePinch(_ gesture: UIPinchGestureRecognizer) {
            guard let view = gesture.view, view.bounds.width > 1, view.bounds.height > 1 else { return }
            let loc = gesture.location(in: view)
            let nx = Float((loc.x / view.bounds.width) * 2.0 - 1.0)
            let ny = Float(1.0 - (loc.y / view.bounds.height) * 2.0)
            sceneController.zoom(scaleFactor: Float(gesture.scale), focalX: nx, focalY: ny, viewportSize: view.bounds.size)
            gesture.scale = 1.0
            controller.wakeRenderer()
        }
    }
}

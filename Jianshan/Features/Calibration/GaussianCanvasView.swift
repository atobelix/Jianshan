import SwiftUI
import MetalKit
import UIKit
import RenderingEngine

/// Fullscreen 3D Gaussian Splatting viewport backed by MetalSplatter (MIT).
/// Supports 1-finger orbit, 2-finger pan, pinch zoom, and double-tap camera reset.
struct GaussianCanvasView: UIViewRepresentable {
    let controller: GaussianViewportController

    func makeCoordinator() -> Coordinator {
        Coordinator(controller: controller)
    }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero)
        controller.attach(to: view)

        let doubleTap = UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handleDoubleTap(_:)))
        doubleTap.numberOfTapsRequired = 2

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
        view.addGestureRecognizer(orbitPan)
        view.addGestureRecognizer(movePan)
        view.addGestureRecognizer(pinch)
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {}

    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        let controller: GaussianViewportController

        init(controller: GaussianViewportController) {
            self.controller = controller
        }

        func gestureRecognizer(
            _ gestureRecognizer: UIGestureRecognizer,
            shouldRecognizeSimultaneouslyWith otherGestureRecognizer: UIGestureRecognizer
        ) -> Bool {
            (gestureRecognizer is UIPinchGestureRecognizer && otherGestureRecognizer is UIPanGestureRecognizer) ||
            (gestureRecognizer is UIPanGestureRecognizer && otherGestureRecognizer is UIPinchGestureRecognizer)
        }

        @MainActor @objc func handleDoubleTap(_ gesture: UITapGestureRecognizer) {
            controller.resetCamera()
        }

        @MainActor @objc func handleOrbit(_ gesture: UIPanGestureRecognizer) {
            guard let view = gesture.view else { return }
            let delta = gesture.translation(in: view)
            controller.orbit(deltaX: Float(delta.x), deltaY: Float(delta.y))
            gesture.setTranslation(.zero, in: view)
        }

        @MainActor @objc func handlePan(_ gesture: UIPanGestureRecognizer) {
            guard let view = gesture.view, gesture.numberOfTouches == 2 else { return }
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

import SwiftUI
import RealityKit
import UIKit
import RenderingEngine

/// Fullscreen 3D interactive RealityKit canvas supporting:
/// - Single-finger drag: smooth orbit rotation
/// - Two-finger pinch + drag simultaneously: focal-point zoom centered on fingers + bounded pan
/// - Double-tap: smoothly reset camera framing (prevents model from ever getting lost)
/// - Single tap: raycast elevation probe / 3D ruler / GCP placement
struct TerrainCanvasView: UIViewRepresentable {
    let controller: TerrainSceneController
    let onTap: (CGPoint, CGSize) -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(controller: controller, onTap: onTap)
    }

    func makeUIView(context: Context) -> ARView {
        let view = ARView(frame: .zero, cameraMode: .nonAR, automaticallyConfigureSession: false)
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

    func updateUIView(_ uiView: ARView, context: Context) {
        controller.updateViewportSize(uiView.bounds.size)
    }

    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        let controller: TerrainSceneController
        let onTap: (CGPoint, CGSize) -> Void

        init(controller: TerrainSceneController, onTap: @escaping (CGPoint, CGSize) -> Void) {
            self.controller = controller
            self.onTap = onTap
        }

        func gestureRecognizer(
            _ gestureRecognizer: UIGestureRecognizer,
            shouldRecognizeSimultaneouslyWith otherGestureRecognizer: UIGestureRecognizer
        ) -> Bool {
            // Allow two-finger pinch and two-finger pan to work seamlessly together
            let isPinchAndTwoFingerPan =
                (gestureRecognizer is UIPinchGestureRecognizer && otherGestureRecognizer is UIPanGestureRecognizer) ||
                (gestureRecognizer is UIPanGestureRecognizer && otherGestureRecognizer is UIPinchGestureRecognizer)
            return isPinchAndTwoFingerPan
        }

        @MainActor @objc func handleTap(_ gesture: UITapGestureRecognizer) {
            guard let view = gesture.view else { return }
            controller.updateViewportSize(view.bounds.size)
            onTap(gesture.location(in: view), view.bounds.size)
        }

        @MainActor @objc func handleDoubleTap(_ gesture: UITapGestureRecognizer) {
            controller.resetCamera()
        }

        @MainActor @objc func handleOrbit(_ gesture: UIPanGestureRecognizer) {
            guard let view = gesture.view else { return }
            switch gesture.state {
            case .began:
                controller.beginOrbit()
            case .changed:
                let delta = gesture.translation(in: view)
                controller.orbit(deltaX: Float(delta.x), deltaY: Float(delta.y))
                gesture.setTranslation(.zero, in: view)
            case .ended, .cancelled:
                let v = gesture.velocity(in: view)
                controller.endOrbit(velocityX: Float(v.x), velocityY: Float(v.y))
            default:
                break
            }
        }

        @MainActor @objc func handlePan(_ gesture: UIPanGestureRecognizer) {
            guard let view = gesture.view, gesture.numberOfTouches == 2 else { return }
            let delta = gesture.translation(in: view)
            controller.pan(deltaX: Float(delta.x), deltaY: Float(delta.y))
            gesture.setTranslation(.zero, in: view)
        }

        @MainActor @objc func handlePinch(_ gesture: UIPinchGestureRecognizer) {
            guard let view = gesture.view, view.bounds.width > 1, view.bounds.height > 1 else { return }
            let loc = gesture.location(in: view)
            // Normalized focal point in [-1, +1] relative to screen center
            let nx = Float((loc.x / view.bounds.width) * 2.0 - 1.0)
            let ny = Float(1.0 - (loc.y / view.bounds.height) * 2.0)
            controller.zoom(scaleFactor: Float(gesture.scale), focalX: nx, focalY: ny)
            gesture.scale = 1.0
        }
    }
}

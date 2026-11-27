import SwiftUI
import ARKit
import RealityKit
import JianshanDomain
import CaptureEngine

struct ARCameraContainerView: UIViewRepresentable {
    let coordinator: ARCaptureCoordinator

    func makeUIView(context: Context) -> ARView {
        let view = ARView(frame: .zero)
        view.debugOptions = [.showFeaturePoints]
        coordinator.attachARView(view)
        return view
    }

    func updateUIView(_ uiView: ARView, context: Context) {}
}

public struct CaptureHUDView: View {
    @Environment(\.dismiss) private var dismiss
    @State private var viewModel: CaptureHUDViewModel
    let showRTKCapsule: Bool
    let onFinishToStudio: (TerrainProject) -> Void

    public init(
        container: DIContainer,
        project: TerrainProject,
        onFinishToStudio: @escaping (TerrainProject) -> Void
    ) {
        self._viewModel = State(initialValue: CaptureHUDViewModel(
            project: project,
            projectStore: container.projectStore,
            gnssSource: container.makeGNSSSource()
        ))
        self.showRTKCapsule = container.configuration.showRTKStatusCapsule
        self.onFinishToStudio = onFinishToStudio
    }

    public var body: some View {
        ZStack {
            ARCameraContainerView(coordinator: viewModel.coordinator)
                .ignoresSafeArea()

            VStack {
                topStatusBar
                Spacer()
                if viewModel.detectedTagCount > 0 {
                    Label("已自动识别 \(viewModel.detectedTagCount) 个 AprilTag 标靶", systemImage: "qrcode.viewfinder")
                        .font(.caption.weight(.semibold))
                        .monospacedDigit()
                        .foregroundStyle(.teal)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 7)
                        .background(.ultraThinMaterial, in: Capsule())
                        .padding(.bottom, 6)
                }
                if let warning = viewModel.warning {
                    qualityWarningPill(warning)
                        .transition(.move(edge: .bottom).combined(with: .opacity))
                        .padding(.bottom, 12)
                }
                bottomControlDock
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)
        }
        .onAppear { viewModel.start() }
        .animation(.easeInOut(duration: 0.2), value: viewModel.warning)
    }

    private var topStatusBar: some View {
        HStack(spacing: 10) {
            Button {
                Task {
                    _ = await viewModel.stopAndFlush()
                    dismiss()
                }
            } label: {
                Image(systemName: "xmark")
                    .font(.headline)
                    .padding(10)
                    .background(.ultraThinMaterial, in: Circle())
            }

            HStack(spacing: 12) {
                Label("\(viewModel.capturedFrames)", systemImage: "camera.aperture")
                    .monospacedDigit()
                Divider().frame(height: 14)
                Label(viewModel.freeStorageText, systemImage: "internaldrive")
                    .monospacedDigit()
                Divider().frame(height: 14)
                Label(viewModel.thermalLabel, systemImage: "thermometer.medium")
            }
            .font(.caption.weight(.medium))
            .padding(.horizontal, 14)
            .padding(.vertical, 9)
            .background(.ultraThinMaterial, in: Capsule())

            Spacer()

            if showRTKCapsule {
                HStack(spacing: 6) {
                    Circle()
                        .fill(rtkIndicatorColor)
                        .frame(width: 8, height: 8)
                    Text(viewModel.rtkFixQuality.displayLabel)
                        .font(.caption2.weight(.semibold))
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 8)
                .background(.ultraThinMaterial, in: Capsule())
            }

            Button("完成") {
                Task {
                    let flushed = await viewModel.stopAndFlush()
                    onFinishToStudio(flushed)
                }
            }
            .font(.subheadline.weight(.semibold))
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(Color.teal, in: Capsule())
            .foregroundStyle(.black)
        }
        .foregroundStyle(.white)
    }

    private var rtkIndicatorColor: Color {
        switch viewModel.rtkFixQuality {
        case .rtkFixed: return .green
        case .rtkFloat, .dgnss: return .yellow
        case .single: return .orange
        case .invalid: return .gray
        }
    }

    private func qualityWarningPill(_ warning: CaptureQualityWarning) -> some View {
        Label(warning.rawValue, systemImage: "exclamationmark.triangle.fill")
            .font(.footnote.weight(.medium))
            .foregroundStyle(.yellow)
            .padding(.horizontal, 16)
            .padding(.vertical, 10)
            .background(.ultraThinMaterial, in: Capsule())
    }

    private var bottomControlDock: some View {
        HStack(alignment: .center) {
            VStack(alignment: .leading, spacing: 8) {
                Button {
                    let next: CapturePreviewMode = viewModel.previewMode == .qualityCheckOnly
                        ? .lightweightSparsePreview : .qualityCheckOnly
                    viewModel.setPreviewMode(next)
                } label: {
                    Label(viewModel.previewMode.title, systemImage: "sparkles.rectangle.stack")
                        .font(.caption.weight(.medium))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .background(.ultraThinMaterial, in: Capsule())
                }

                Button {
                    viewModel.lockIntrinsics()
                } label: {
                    Label(viewModel.isFocusLocked ? "内参已锁" : "锁定内参", systemImage: viewModel.isFocusLocked ? "lock.fill" : "lock.open")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(viewModel.isFocusLocked ? .teal : .white)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .background(.ultraThinMaterial, in: Capsule())
                }
            }

            Spacer()

            VStack(spacing: 8) {
                Button {
                    if viewModel.isAutoCapture {
                        viewModel.toggleRecording()
                    } else {
                        viewModel.triggerManualCapture()
                    }
                } label: {
                    ZStack {
                        Circle()
                            .strokeBorder(.white, lineWidth: 4)
                            .frame(width: 76, height: 76)
                        if viewModel.isAutoCapture && viewModel.isRecording {
                            RoundedRectangle(cornerRadius: 8)
                                .fill(.red)
                                .frame(width: 30, height: 30)
                        } else {
                            Circle()
                                .fill(viewModel.isAutoCapture ? .teal : .white)
                                .frame(width: 60, height: 60)
                        }
                    }
                }

                Button {
                    viewModel.toggleAutoCapture()
                } label: {
                    Text(viewModel.isAutoCapture ? "自动抽帧" : "手动单拍")
                        .font(.caption2.weight(.semibold))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(.ultraThinMaterial, in: Capsule())
                }
            }

            Spacer()

            VStack(alignment: .trailing, spacing: 6) {
                let pct = Int(viewModel.estimatedOverlap * 100)
                HStack(spacing: 6) {
                    Circle()
                        .fill(pct >= 60 ? .green : .yellow)
                        .frame(width: 9, height: 9)
                    Text("重叠 \(pct)%")
                        .font(.caption.weight(.semibold))
                        .monospacedDigit()
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(.ultraThinMaterial, in: Capsule())
            }
            .frame(minWidth: 96, alignment: .trailing)
        }
        .foregroundStyle(.white)
        .padding(.bottom, 10)
    }
}

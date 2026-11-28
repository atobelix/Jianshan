import SwiftUI
import ARKit
import RealityKit
import JianshanDomain
import CaptureEngine

struct ARCameraContainerView: UIViewRepresentable {
    let coordinator: ARCaptureCoordinator

    func makeUIView(context: Context) -> ARView {
        let view = ARView(frame: .zero)
        coordinator.attachARView(view)
        return view
    }

    func updateUIView(_ uiView: ARView, context: Context) {}
}

/// Minimalist Apple-HIG capture HUD:
/// - Clean safe-area top bar (Close / Frames + Verified Coverage / Done)
/// - External RTK indicator shown ONLY when a real BLE/TCP RTK receiver is active
/// - Single centered shutter button (auto-locks intrinsics & auto-captures keyframes)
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
        let useLiveRTK = container.configuration.gnssSourceKind.isExternalLiveRTK
        self._viewModel = State(initialValue: CaptureHUDViewModel(
            project: project,
            projectStore: container.projectStore,
            gnssSource: useLiveRTK ? container.makeGNSSSource() : nil
        ))
        self.showRTKCapsule = useLiveRTK
        self.onFinishToStudio = onFinishToStudio
    }

    public var body: some View {
        ZStack {
            ARCameraContainerView(coordinator: viewModel.coordinator)
                .ignoresSafeArea()

            VStack(spacing: 0) {
                topBar
                    .padding(.horizontal, 16)
                    .padding(.top, 8)

                if !viewModel.isPlaneCalibrated {
                    Label("左右缓慢移动手机以校准平面与真实尺度", systemImage: "viewfinder")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 7)
                        .background(.ultraThinMaterial, in: Capsule())
                        .padding(.top, 10)
                        .transition(.opacity)
                } else if !viewModel.isRecording {
                    Label("平面尺度已校准 · 点击快门开始扫描", systemImage: "checkmark.circle.fill")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.teal)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 7)
                        .background(.ultraThinMaterial, in: Capsule())
                        .padding(.top, 10)
                        .transition(.opacity)
                }

                Spacer()

                if viewModel.detectedTagCount > 0 {
                    Label("已识别 \(viewModel.detectedTagCount) 个标靶", systemImage: "qrcode.viewfinder")
                        .font(.caption.weight(.semibold))
                        .monospacedDigit()
                        .foregroundStyle(.teal)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 7)
                        .background(.ultraThinMaterial, in: Capsule())
                        .padding(.bottom, 8)
                }

                if let warning = viewModel.warning {
                    Label(warning.rawValue, systemImage: "exclamationmark.triangle.fill")
                        .font(.footnote.weight(.medium))
                        .foregroundStyle(.yellow)
                        .padding(.horizontal, 16)
                        .padding(.vertical, 9)
                        .background(.ultraThinMaterial, in: Capsule())
                        .transition(.opacity)
                        .padding(.bottom, 14)
                }

                shutterDock
                    .padding(.bottom, 22)
            }
        }
        .onAppear { viewModel.start() }
        .animation(.easeInOut(duration: 0.2), value: viewModel.warning)
    }

    private var topBar: some View {
        HStack(spacing: 10) {
            Button {
                Task {
                    _ = await viewModel.stopAndFlush()
                    dismiss()
                }
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 16, weight: .semibold))
                    .frame(width: 40, height: 40)
                    .background(.ultraThinMaterial, in: Circle())
            }

            Spacer(minLength: 4)

            HStack(spacing: 10) {
                Circle()
                    .fill(viewModel.estimatedOverlap >= 0.60 ? Color.green : Color.yellow)
                    .frame(width: 8, height: 8)
                Text("\(viewModel.capturedFrames) 帧")
                    .monospacedDigit()
                if viewModel.coverageAreaSqMeters >= 0.1 {
                    Text("·")
                        .foregroundStyle(.secondary)
                    Text(String(format: "%.1f m²", viewModel.coverageAreaSqMeters))
                        .monospacedDigit()
                }
                if showRTKCapsule {
                    Text("·")
                        .foregroundStyle(.secondary)
                    Text(viewModel.rtkFixQuality.displayLabel)
                        .foregroundStyle(viewModel.rtkFixQuality == .rtkFixed ? .green : .yellow)
                }
            }
            .font(.caption.weight(.semibold))
            .frame(height: 40)
            .padding(.horizontal, 14)
            .background(.ultraThinMaterial, in: Capsule())

            Spacer(minLength: 4)

            Button {
                Task {
                    let flushed = await viewModel.stopAndFlush()
                    onFinishToStudio(flushed)
                }
            } label: {
                Text("完成")
                    .font(.subheadline.weight(.semibold))
                    .frame(height: 40)
                    .padding(.horizontal, 16)
                    .background(Color.teal, in: Capsule())
                    .foregroundStyle(.black)
            }
        }
        .foregroundStyle(.white)
    }

    private var shutterDock: some View {
        VStack(spacing: 10) {
            Button {
                viewModel.toggleRecording()
            } label: {
                ZStack {
                    Circle()
                        .strokeBorder(.white, lineWidth: 4)
                        .frame(width: 76, height: 76)
                    if viewModel.isRecording {
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .fill(Color.red)
                            .frame(width: 28, height: 28)
                    } else {
                        Circle()
                            .fill(Color.teal)
                            .frame(width: 60, height: 60)
                    }
                }
            }

            Text(viewModel.isRecording ? "缓步移动扫描中 · 点击暂停" : "点击开始自动采集")
                .font(.caption.weight(.medium))
                .foregroundStyle(.white.opacity(0.85))
                .padding(.horizontal, 12)
                .padding(.vertical, 5)
                .background(.ultraThinMaterial, in: Capsule())
        }
    }
}

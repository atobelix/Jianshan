import SwiftUI
import JianshanDomain
import CaptureEngine

struct LiveScanMetalContainerView: UIViewRepresentable {
    let coordinator: ARCaptureCoordinator

    func makeUIView(context: Context) -> LiveScanMetalView {
        let view = LiveScanMetalView(frame: .zero)
        coordinator.attachMetalView(view)
        return view
    }

    func updateUIView(_ uiView: LiveScanMetalView, context: Context) {}
}

/// Minimalist Apple-HIG capture HUD over the single-MTKView live scan renderer.
/// Keeps the viewfinder uncluttered so the live translucent triangle mesh directly guides
/// covered (teal) vs uncovered (warm amber) areas without noisy text banners.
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
            LiveScanMetalContainerView(coordinator: viewModel.coordinator)
                .ignoresSafeArea()

            VStack(spacing: 0) {
                topBar
                    .padding(.horizontal, 16)
                    .padding(.top, 8)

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
                    .padding(.bottom, 26)
            }
        }
        .onAppear { viewModel.start() }
        .animation(.easeInOut(duration: 0.2), value: viewModel.warning)
    }

    private var topBar: some View {
        HStack(spacing: 8) {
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

            HStack(spacing: 8) {
                Text("\(viewModel.capturedFrames) 帧")
                    .monospacedDigit()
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

            Button {
                viewModel.toggleExposureLock()
            } label: {
                Image(systemName: viewModel.isExposureLocked ? "lock.fill" : "sun.max")
                    .font(.system(size: 14, weight: .semibold))
                    .frame(width: 36, height: 36)
                    .background(
                        viewModel.isExposureLocked ? AnyShapeStyle(Color.teal) : AnyShapeStyle(.ultraThinMaterial),
                        in: Circle()
                    )
                    .foregroundStyle(viewModel.isExposureLocked ? .black : .white)
            }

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
                    .background(viewModel.capturedFrames >= 5 ? Color.teal : Color.white.opacity(0.18), in: Capsule())
                    .foregroundStyle(viewModel.capturedFrames >= 5 ? .black : .white.opacity(0.55))
            }
            .disabled(viewModel.capturedFrames < 5)
        }
        .foregroundStyle(.white)
    }

    private var shutterDock: some View {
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
    }
}

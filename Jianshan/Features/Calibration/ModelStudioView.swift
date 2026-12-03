import SwiftUI
import JianshanDomain
import RenderingEngine

/// Clean, unified Apple-HIG 3D Model Studio:
/// - Already-reconstructed projects open directly into full-screen 3D view (no intrusive rebuild drawer)
/// - Defaults to Real Photographic RGB surface with 1-tap toggle to Hypsometric Elevation + Contours
/// - Live 3D iterative convergence visualization during reconstruction
/// - Advanced workflows (Re-reconstruct, Scale Bar, GCP Calibration, Export) neatly housed in the `···` menu
public struct ModelStudioView: View {
    @Environment(\.dismiss) private var dismiss
    @State private var viewModel: ModelStudioViewModel
    @State private var showingCalibrationSheet = false
    @State private var showingRebuildSheet = false
    @State private var showingExportSheet = false
    @State private var editingGCP: ControlPoint?
    @State private var scaleBarLengthText = "1.00"

    public init(container: DIContainer, project: TerrainProject) {
        self._viewModel = State(initialValue: ModelStudioViewModel(container: container, project: project))
    }

    public var body: some View {
        ZStack {
            if viewModel.renderMode == .realColor && viewModel.hasGaussianSplat && !viewModel.isReconstructing {
                GaussianCanvasView(
                    controller: viewModel.gaussianController,
                    sceneController: viewModel.sceneController
                ) { point, size in
                    viewModel.handleCanvasTap(at: point, viewportSize: size)
                }
                .ignoresSafeArea()
            } else {
                TerrainCanvasView(controller: viewModel.sceneController) { point, size in
                    viewModel.handleCanvasTap(at: point, viewportSize: size)
                }
                .ignoresSafeArea()
            }

            // Unified 2D-projected measurement & GCP overlay (works identically over 3DGS and Mesh)
            if !viewModel.isReconstructing {
                measurementOverlay
                    .ignoresSafeArea()
                    .allowsHitTesting(false)
            }

            // Screen-center precision crosshair when measuring (Review Item H: zero finger occlusion)
            if viewModel.interactionMode == .measureDistance && !viewModel.isReconstructing {
                Image(systemName: "plus.circle")
                    .font(.system(size: 28, weight: .light))
                    .foregroundStyle(.white.opacity(0.9))
                    .shadow(color: .black.opacity(0.6), radius: 3)
                    .allowsHitTesting(false)
            }

            VStack(spacing: 12) {
                topBar
                if viewModel.interactionMode != .probe {
                    activeModeBanner
                }
                Spacer()

                if let error = viewModel.errorMessage {
                    toastPill(error, isError: true)
                } else if let status = viewModel.statusMessage {
                    toastPill(status, isError: false)
                }

                if viewModel.interactionMode == .measureDistance && !viewModel.isReconstructing {
                    Button {
                        viewModel.captureCrosshairPoint()
                    } label: {
                        let waitingForEnd = viewModel.measureStartPoint != nil && viewModel.measureEndPoint == nil
                        Label(waitingForEnd ? "瞄准并定终点" : "瞄准并定起点", systemImage: "scope")
                            .font(.subheadline.weight(.semibold))
                            .padding(.horizontal, 18)
                            .padding(.vertical, 10)
                            .background(Color.teal, in: Capsule())
                            .foregroundStyle(.black)
                    }
                }

                if let dist = viewModel.measuredDistanceMeters {
                    HStack(spacing: 10) {
                        Image(systemName: "ruler.fill")
                            .foregroundStyle(.teal)
                        Text(formattedDistance(dist, uncertainty: viewModel.measuredUncertaintyMeters))
                            .font(.headline.weight(.bold))
                            .monospacedDigit()
                        Button {
                            viewModel.clearMeasurement()
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(.secondary)
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 10)
                    .background(.ultraThinMaterial, in: Capsule())
                    .foregroundStyle(.white)
                }

                if let probe = viewModel.latestProbe {
                    ElevationProbeBubble(reading: probe) {
                        viewModel.latestProbe = nil
                    }
                }

                bottomDock
            }
            .padding(.horizontal, 16)
            .padding(.top, 8)
            .padding(.bottom, 18)

            // Show elevation legend ONLY in hypsometric mode and when a mesh exists
            if viewModel.hasReconstructedMesh && viewModel.renderMode == .hypsometric && !viewModel.isReconstructing {
                HStack {
                    Spacer()
                    ElevationLegendView(
                        minElevation: viewModel.sceneController.minElevation,
                        maxElevation: viewModel.sceneController.maxElevation,
                        contourInterval: $viewModel.contourInterval,
                        showContours: $viewModel.showContours,
                        onChange: { viewModel.updateContourSettings() }
                    )
                    .padding(.trailing, 14)
                }
            }
        }
        .task { await viewModel.loadInitialState() }
        .onDisappear { viewModel.stopListeners() }
        .sheet(isPresented: $showingCalibrationSheet) {
            CalibrationSheetView(
                viewModel: viewModel,
                onEditGCP: { editingGCP = $0 },
                onPickOnSurface: {
                    showingCalibrationSheet = false
                    viewModel.interactionMode = .pickGCP
                }
            )
            .presentationDetents([.medium, .large])
            .presentationCornerRadius(24)
        }
        .sheet(isPresented: $showingRebuildSheet) {
            RebuildOptionsSheet(viewModel: viewModel)
                .presentationDetents([.height(290)])
                .presentationCornerRadius(24)
        }
        .sheet(isPresented: $showingExportSheet) {
            ExportSheetView(viewModel: viewModel)
                .presentationDetents([.medium])
        }
        .sheet(item: $editingGCP) { gcp in
            GCPEditorSheet(point: gcp, latestGNSS: viewModel.latestGNSS) { updated in
                Task { await viewModel.saveControlPoint(updated) }
            }
            .presentationDetents([.medium, .large])
        }
        .sheet(item: $viewModel.pendingNewGCP) { newGCP in
            GCPEditorSheet(point: newGCP, latestGNSS: viewModel.latestGNSS) { saved in
                Task { await viewModel.saveControlPoint(saved) }
            }
            .presentationDetents([.medium, .large])
        }
        .alert("输入已知标尺长度（米）", isPresented: $viewModel.showingScaleBarPrompt) {
            TextField("例如 1.00", text: $scaleBarLengthText)
                .keyboardType(.decimalPad)
            Button("取消", role: .cancel) {
                viewModel.scaleBarPoints.removeAll()
                viewModel.interactionMode = .probe
            }
            Button("应用比例尺") {
                if let meters = Double(scaleBarLengthText) {
                    Task { await viewModel.applyKnownScaleBar(distanceMeters: meters) }
                }
            }
        }
    }

    private var measurementOverlay: some View {
        let _ = viewModel.cameraRevision
        let snapshot = viewModel.sceneController.projectionSnapshot()
        let startPt = viewModel.measureStartPoint
        let endPt = viewModel.measureEndPoint
        let scalePts = viewModel.scaleBarPoints
        let gcpPins: [([Double], Bool)] = (viewModel.hasGaussianSplat && viewModel.renderMode == .realColor)
            ? viewModel.calibration.controlPoints.map { ($0.localPosition, $0.isOutlier) }
            : []

        return Canvas { ctx, size in
            func drawPin(_ pt: CGPoint, fill: Color, radius: CGFloat = 6) {
                let rect = CGRect(x: pt.x - radius, y: pt.y - radius, width: radius * 2, height: radius * 2)
                ctx.fill(Path(ellipseIn: rect), with: .color(fill))
                ctx.stroke(Path(ellipseIn: rect), with: .color(.white), lineWidth: 2)
            }
            if let start = startPt,
               let pA = snapshot.projectLocalPoint(start, in: size) {
                if let end = endPt,
                   let pB = snapshot.projectLocalPoint(end, in: size) {
                    var line = Path()
                    line.move(to: pA)
                    line.addLine(to: pB)
                    ctx.stroke(line, with: .color(.teal), style: StrokeStyle(lineWidth: 2.5, lineCap: .round))
                    drawPin(pB, fill: .teal)
                }
                drawPin(pA, fill: .teal)
            }
            for pt in scalePts {
                if let sp = snapshot.projectLocalPoint(pt, in: size) {
                    drawPin(sp, fill: .orange)
                }
            }
            for (localPos, isOutlier) in gcpPins {
                if let sp = snapshot.projectLocalPoint(localPos, in: size) {
                    drawPin(sp, fill: isOutlier ? .red : .teal, radius: 5)
                }
            }
        }
    }

    private func formattedDistance(_ meters: Double, uncertainty: Double?) -> String {
        if meters < 1.0 {
            if let u = uncertainty, u > 0.001 {
                return String(format: "%.1f ± %.1f cm", meters * 100.0, u * 100.0)
            }
            return String(format: "%.1f cm", meters * 100.0)
        } else {
            if let u = uncertainty, u > 0.001 {
                return String(format: "%.2f ± %.2f m", meters, u)
            }
            return String(format: "%.3f m", meters)
        }
    }

    private var topBar: some View {
        HStack(spacing: 10) {
            Button { dismiss() } label: {
                Image(systemName: "chevron.left")
                    .font(.system(size: 16, weight: .semibold))
                    .frame(width: 40, height: 40)
                    .background(.ultraThinMaterial, in: Circle())
            }

            VStack(alignment: .leading, spacing: 1) {
                Text(viewModel.project.name)
                    .font(.subheadline.weight(.semibold))
                    .lineLimit(1)
                Text(viewModel.project.accuracyStatus.badgeText)
                    .font(.caption2)
                    .monospacedDigit()
                    .foregroundStyle(.teal)
            }
            .frame(height: 40)
            .padding(.horizontal, 14)
            .background(.ultraThinMaterial, in: Capsule())

            Spacer()

            Button {
                viewModel.toggleMeasureMode()
            } label: {
                Image(systemName: "ruler")
                    .font(.system(size: 16, weight: .semibold))
                    .frame(width: 40, height: 40)
                    .background(
                        viewModel.interactionMode == .measureDistance ? AnyShapeStyle(Color.teal) : AnyShapeStyle(.ultraThinMaterial),
                        in: Circle()
                    )
                    .foregroundStyle(viewModel.interactionMode == .measureDistance ? .black : .white)
            }

            Menu {
                Button("控制点配准 (GCP)", systemImage: "mappin.and.ellipse") {
                    showingCalibrationSheet = true
                }
                Button("已知标尺定标", systemImage: "ruler") {
                    viewModel.scaleBarPoints.removeAll()
                    viewModel.interactionMode = .scaleBar
                }
                Divider()
                Button("导出成果 (.las / .dxf / .obj / PDF)", systemImage: "square.and.arrow.up") {
                    showingExportSheet = true
                }
                Button("重新重建模型", systemImage: "arrow.triangle.2.circlepath") {
                    showingRebuildSheet = true
                }
            } label: {
                Image(systemName: "ellipsis")
                    .font(.system(size: 16, weight: .semibold))
                    .frame(width: 40, height: 40)
                    .background(.ultraThinMaterial, in: Circle())
            }
        }
        .foregroundStyle(.white)
    }

    private var activeModeBanner: some View {
        HStack(spacing: 10) {
            let promptText: String = {
                switch viewModel.interactionMode {
                case .measureDistance:
                    let waitingForEnd = viewModel.measureStartPoint != nil && viewModel.measureEndPoint == nil
                    return waitingForEnd ? "点击终点完成测距" : "点击起点测量 3D 距离"
                case .pickGCP:
                    return "点击模型表面放置控制点"
                case .scaleBar:
                    return "依次点击标尺两端点"
                case .probe:
                    return ""
                }
            }()
            Text(promptText)
                .font(.caption.weight(.semibold))
            Button("完成") {
                viewModel.clearMeasurement()
                viewModel.interactionMode = .probe
                viewModel.scaleBarPoints.removeAll()
            }
            .font(.caption.weight(.bold))
            .foregroundStyle(.teal)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(.ultraThinMaterial, in: Capsule())
        .foregroundStyle(.white)
    }

    @ViewBuilder
    private var bottomDock: some View {
        if viewModel.isReconstructing {
            // Live iterative 3D reconstruction progress pill
            HStack(spacing: 12) {
                ProgressView(value: viewModel.reconstructionProgress?.fractionCompleted ?? 0.1)
                    .progressViewStyle(.circular)
                    .tint(.teal)
                VStack(alignment: .leading, spacing: 2) {
                    Text(viewModel.reconstructionProgress?.message ?? "正在迭代求解三维地形...")
                        .font(.caption.weight(.semibold))
                        .lineLimit(1)
                    if let frac = viewModel.reconstructionProgress?.fractionCompleted {
                        Text("进度 \(Int(frac * 100))%")
                            .font(.caption2)
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                    }
                }
                Spacer(minLength: 8)
                Button("取消") { viewModel.cancelReconstruction() }
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.red)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)
            .background(.ultraThinMaterial, in: Capsule())
            .foregroundStyle(.white)
        } else if !viewModel.hasReconstructedMesh {
            // Clean single action prompt when model has not been built yet
            Button {
                viewModel.startReconstruction()
            } label: {
                Label("开始三维重建（\(viewModel.project.frameCount) 帧）", systemImage: "cube.fill")
                    .font(.subheadline.weight(.semibold))
                    .frame(height: 48)
                    .padding(.horizontal, 24)
                    .background(Color.teal, in: Capsule())
                    .foregroundStyle(.black)
            }
        } else {
            // Clean unified render-mode switcher for completed models
            HStack(spacing: 4) {
                ForEach(TerrainRenderMode.allCases) { mode in
                    Button {
                        viewModel.setRenderMode(mode)
                    } label: {
                        Text(mode.rawValue)
                            .font(.subheadline.weight(.semibold))
                            .frame(height: 36)
                            .padding(.horizontal, 18)
                            .background(
                                Capsule().fill(viewModel.renderMode == mode ? Color.teal : Color.clear)
                            )
                            .foregroundStyle(viewModel.renderMode == mode ? .black : .white)
                    }
                }
            }
            .padding(4)
            .background(.ultraThinMaterial, in: Capsule())
        }
    }

    private func toastPill(_ text: String, isError: Bool) -> some View {
        Text(text)
            .font(.caption.weight(.medium))
            .foregroundStyle(isError ? .red : .teal)
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(.ultraThinMaterial, in: Capsule())
    }
}

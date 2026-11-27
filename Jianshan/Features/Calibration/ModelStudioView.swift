import SwiftUI
import JianshanDomain

public struct ModelStudioView: View {
    @Environment(\.dismiss) private var dismiss
    @State private var viewModel: ModelStudioViewModel
    @State private var sheetDetent: PresentationDetent = .height(140)
    @State private var showingInspectorSheet = true
    @State private var showingExportSheet = false
    @State private var editingGCP: ControlPoint?
    @State private var scaleBarLengthText = "1.00"

    public init(container: DIContainer, project: TerrainProject) {
        self._viewModel = State(initialValue: ModelStudioViewModel(container: container, project: project))
    }

    public var body: some View {
        ZStack {
            TerrainCanvasView(controller: viewModel.sceneController) { point in
                viewModel.handleCanvasTap(at: point)
            }
            .ignoresSafeArea()

            if !viewModel.sceneController.hasLoadedModel {
                VStack(spacing: 10) {
                    Image(systemName: "cube.transparent")
                        .font(.system(size: 42))
                        .foregroundStyle(.teal.opacity(0.8))
                    Text("尚未生成三维地形模型")
                        .font(.headline)
                    Text("请在下方抽屉点击「手动触发重建」，将采集的关键帧与点云转为三维网格。")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 40)
                }
                .padding(.bottom, 120)
            }

            VStack {
                topStudioHeader
                modeSelectorBar
                Spacer()
                if let probe = viewModel.latestProbe {
                    ElevationProbeBubble(reading: probe) {
                        viewModel.latestProbe = nil
                    }
                    .padding(.bottom, 150)
                }
            }
            .padding(.horizontal, 16)
            .padding(.top, 10)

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
        .task { await viewModel.loadInitialState() }
        .onDisappear { viewModel.stopListeners() }
        .sheet(isPresented: $showingInspectorSheet) {
            studioDrawerContent
                .presentationDetents([.height(140), .medium, .large], selection: $sheetDetent)
                .presentationBackgroundInteraction(.enabled(upThrough: .medium))
                .presentationCornerRadius(24)
                .interactiveDismissDisabled()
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
            Button("取消", role: .cancel) { viewModel.scaleBarPoints.removeAll() }
            Button("应用比例尺") {
                if let meters = Double(scaleBarLengthText) {
                    Task { await viewModel.applyKnownScaleBar(distanceMeters: meters) }
                }
            }
        }
    }

    private var topStudioHeader: some View {
        HStack {
            Button {
                showingInspectorSheet = false
                dismiss()
            } label: {
                Image(systemName: "chevron.left")
                    .font(.headline)
                    .padding(11)
                    .background(.ultraThinMaterial, in: Circle())
            }

            VStack(alignment: .leading, spacing: 2) {
                Text(viewModel.project.name)
                    .font(.subheadline.weight(.semibold))
                Text(viewModel.project.accuracyStatus.badgeText)
                    .font(.caption2)
                    .monospacedDigit()
                    .foregroundStyle(.teal)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(.ultraThinMaterial, in: Capsule())

            Spacer()

            Button {
                Task { await viewModel.autoLevelWithIMUGravity() }
            } label: {
                Image(systemName: "level")
                    .font(.subheadline)
                    .padding(10)
                    .background(.ultraThinMaterial, in: Circle())
            }

            Button {
                showingExportSheet = true
            } label: {
                Label("导出", systemImage: "square.and.arrow.up")
                    .font(.subheadline.weight(.semibold))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 9)
                    .background(.ultraThinMaterial, in: Capsule())
            }
        }
        .foregroundStyle(.white)
    }

    private var modeSelectorBar: some View {
        HStack(spacing: 6) {
            ForEach(StudioInteractionMode.allCases) { mode in
                Button {
                    viewModel.interactionMode = mode
                } label: {
                    Text(mode.rawValue)
                        .font(.caption.weight(.semibold))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(
                            Capsule().fill(viewModel.interactionMode == mode ? Color.teal : Color.clear)
                        )
                        .foregroundStyle(viewModel.interactionMode == mode ? .black : .white)
                }
            }
        }
        .padding(4)
        .background(.ultraThinMaterial, in: Capsule())
    }

    private var studioDrawerContent: some View {
        VStack(spacing: 14) {
            Picker("工作台模式", selection: $viewModel.selectedTab) {
                ForEach(ModelStudioViewModel.SheetTab.allCases) { tab in
                    Text(tab.rawValue).tag(tab)
                }
            }
            .pickerStyle(.segmented)
            .padding(.horizontal, 16)
            .padding(.top, 18)

            if let error = viewModel.errorMessage {
                Text(error).font(.caption).foregroundStyle(.red).padding(.horizontal, 16)
            } else if let status = viewModel.statusMessage {
                Text(status).font(.caption).foregroundStyle(.teal).padding(.horizontal, 16)
            }

            ScrollView {
                switch viewModel.selectedTab {
                case .reconstruction:
                    reconstructionTab
                case .calibration:
                    calibrationTab
                }
            }
        }
    }

    private var reconstructionTab: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("建模精度档位")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            HStack(spacing: 10) {
                ForEach(ReconstructionQuality.allCases) { quality in
                    Button {
                        viewModel.selectedQuality = quality
                    } label: {
                        VStack(spacing: 4) {
                            Text(quality.displayName).font(.subheadline.weight(.semibold))
                            Text(quality.subtitle).font(.caption2).foregroundStyle(.secondary).lineLimit(1)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 10)
                        .background(
                            RoundedRectangle(cornerRadius: 12)
                                .fill(viewModel.selectedQuality == quality ? Color.teal.opacity(0.24) : Color.white.opacity(0.06))
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 12)
                                .strokeBorder(viewModel.selectedQuality == quality ? Color.teal : .clear, lineWidth: 1.2)
                        )
                    }
                    .buttonStyle(.plain)
                }
            }

            if viewModel.isReconstructing, let progress = viewModel.reconstructionProgress {
                HStack(spacing: 14) {
                    ProgressView(value: progress.fractionCompleted)
                        .progressViewStyle(.circular)
                        .tint(.teal)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(progress.message).font(.subheadline)
                        if let rem = progress.estimatedRemainingSeconds {
                            Text("预计剩余 \(Int(rem)) 秒").font(.caption).monospacedDigit().foregroundStyle(.secondary)
                        }
                    }
                    Spacer()
                    Button("取消", role: .destructive) { viewModel.cancelReconstruction() }
                        .font(.caption.weight(.semibold))
                }
                .padding(12)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
            } else {
                Button {
                    viewModel.startReconstruction()
                } label: {
                    Label("手动触发重建 (\(viewModel.project.frameCount) 帧)", systemImage: "cube.fill")
                        .font(.headline)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 13)
                        .background(Color.teal, in: RoundedRectangle(cornerRadius: 14))
                        .foregroundStyle(.black)
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.bottom, 24)
    }

    private var calibrationTab: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("七参数配准均方根误差 (RMSE)")
                        .font(.caption).foregroundStyle(.secondary)
                    if let rmse = viewModel.calibration.transform?.rmseMeters {
                        Text(String(format: "± %.2f cm (%.4f m)", rmse * 100.0, rmse))
                            .font(.title3.weight(.bold)).monospacedDigit()
                            .foregroundStyle(rmse < 0.05 ? .green : .yellow)
                    } else {
                        Text("待解算（请切换到「表面打点」选取 ≥3 个控制点）")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                Spacer()
                Button("解算高程") {
                    Task { await viewModel.solveGeoreferencing() }
                }
                .font(.subheadline.weight(.semibold))
                .padding(.horizontal, 14)
                .padding(.vertical, 9)
                .background(Color.teal, in: Capsule())
                .foregroundStyle(.black)
                .disabled(viewModel.calibration.controlPoints.count < 3)
            }
            .padding(12)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))

            HStack {
                Text("控制点列表 (\(viewModel.calibration.controlPoints.count))")
                    .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                Spacer()
                Button {
                    viewModel.interactionMode = .pickGCP
                    sheetDetent = .height(140)
                    viewModel.statusMessage = "请直接点击 3D 地形模型表面放置控制点。"
                } label: {
                    Label("在 3D 表面打点", systemImage: "mappin.and.ellipse")
                        .font(.caption.weight(.semibold)).foregroundStyle(.teal)
                }
            }

            ForEach(viewModel.calibration.controlPoints) { gcp in
                HStack {
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 6) {
                            Text(gcp.label).font(.subheadline.weight(.semibold))
                            if gcp.isOutlier {
                                Text("残差异常")
                                    .font(.caption2.weight(.bold))
                                    .padding(.horizontal, 6).padding(.vertical, 2)
                                    .background(Color.red.opacity(0.25), in: Capsule())
                                    .foregroundStyle(.red)
                            }
                        }
                        if let proj = gcp.projected {
                            Text(String(format: "E %.2f  N %.2f  H %.3f m", proj.easting, proj.northing, proj.orthometricHeight))
                                .font(.caption2).monospacedDigit().foregroundStyle(.secondary)
                        } else if let geo = gcp.geodetic {
                            Text(String(format: "%.6f°, %.6f°  H_ellip %.2f m", geo.latitude, geo.longitude, geo.ellipsoidalHeight))
                                .font(.caption2).monospacedDigit().foregroundStyle(.secondary)
                        } else {
                            Text("点击右侧铅笔录入真实坐标或扫码导入")
                                .font(.caption2).foregroundStyle(.orange)
                        }
                    }
                    Spacer()
                    if let res = gcp.residualMeters {
                        Text(String(format: "%.1fcm", res * 100.0))
                            .font(.caption.weight(.semibold)).monospacedDigit()
                            .foregroundStyle(gcp.isOutlier ? .red : .teal)
                    }
                    Button { editingGCP = gcp } label: {
                        Image(systemName: "pencil.circle").font(.title3).foregroundStyle(.secondary)
                    }
                    Button(role: .destructive) {
                        Task { await viewModel.deleteControlPoint(id: gcp.id) }
                    } label: {
                        Image(systemName: "trash").font(.caption).foregroundStyle(.red.opacity(0.8))
                    }
                }
                .padding(10)
                .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 12))
                .onTapGesture { viewModel.focusOnControlPoint(gcp) }
            }
        }
        .padding(.horizontal, 16)
        .padding(.bottom, 24)
    }
}

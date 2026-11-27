import SwiftUI
import RealityKit
import JianshanDomain
import RenderingEngine

struct TerrainCanvasRepresentable: UIViewRepresentable {
    let controller: TerrainSceneController
    let onTap: (CGPoint) -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(onTap: onTap)
    }

    func makeUIView(context: Context) -> ARView {
        let view = ARView(frame: .zero, cameraMode: .nonAR, automaticallyConfigureSession: false)
        controller.attach(to: view)
        let tap = UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handleTap(_:)))
        view.addGestureRecognizer(tap)
        return view
    }

    func updateUIView(_ uiView: ARView, context: Context) {}

    final class Coordinator: NSObject {
        let onTap: (CGPoint) -> Void
        init(onTap: @escaping (CGPoint) -> Void) { self.onTap = onTap }

        @objc func handleTap(_ gesture: UITapGestureRecognizer) {
            guard let view = gesture.view else { return }
            onTap(gesture.location(in: view))
        }
    }
}

public struct ModelStudioView: View {
    @Environment(\.dismiss) private var dismiss
    @State private var viewModel: ModelStudioViewModel
    @State private var sheetDetent: PresentationDetent = .height(140)
    @State private var showingInspectorSheet = true
    @State private var showingExportSheet = false
    @State private var editingGCP: ControlPoint?

    public init(container: DIContainer, project: TerrainProject) {
        self._viewModel = State(initialValue: ModelStudioViewModel(container: container, project: project))
    }

    public var body: some View {
        ZStack {
            TerrainCanvasRepresentable(controller: viewModel.sceneController) { point in
                viewModel.probeTerrain(at: point)
            }
            .ignoresSafeArea()

            VStack {
                topStudioHeader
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
        .task {
            await viewModel.loadInitialState()
        }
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
            GCPEditorSheet(point: gcp) { updated in
                viewModel.updateControlPoint(updated)
            }
            .presentationDetents([.medium])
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
                Text(error)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .padding(.horizontal, 16)
            } else if let status = viewModel.statusMessage {
                Text(status)
                    .font(.caption)
                    .foregroundStyle(.teal)
                    .padding(.horizontal, 16)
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
                            Text(quality.displayName)
                                .font(.subheadline.weight(.semibold))
                            Text(quality.subtitle)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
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
                        Text(progress.message)
                            .font(.subheadline)
                        if let rem = progress.estimatedRemainingSeconds {
                            Text("预计剩余 \(Int(rem)) 秒")
                                .font(.caption)
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                        }
                    }
                    Spacer()
                    Button("取消", role: .destructive) {
                        viewModel.cancelReconstruction()
                    }
                    .font(.caption.weight(.semibold))
                }
                .padding(12)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
            } else {
                Button {
                    viewModel.startReconstruction()
                } label: {
                    Label("手动触发端侧重建 (\(viewModel.project.frameCount) 帧)", systemImage: "cube.fill")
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
            // Prominent RMSE card
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("七参数配准均方根误差 (RMSE)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    if let rmse = viewModel.calibration.transform?.rmseMeters {
                        Text(String(format: "± %.2f cm (%.4f m)", rmse * 100.0, rmse))
                            .font(.title3.weight(.bold))
                            .monospacedDigit()
                            .foregroundStyle(rmse < 0.05 ? .green : .yellow)
                    } else {
                        Text("待解算（需至少 3 个控制点）")
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(.secondary)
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
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                Button {
                    viewModel.addSampleControlPoint()
                } label: {
                    Label("添加控制点", systemImage: "plus.circle.fill")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.teal)
                }
            }

            ForEach(viewModel.calibration.controlPoints) { gcp in
                HStack {
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 6) {
                            Text(gcp.label)
                                .font(.subheadline.weight(.semibold))
                            if gcp.isOutlier {
                                Text("残差异常")
                                    .font(.caption2.weight(.bold))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(Color.red.opacity(0.25), in: Capsule())
                                    .foregroundStyle(.red)
                            }
                        }
                        if let proj = gcp.projected {
                            Text(String(format: "E %.2f  N %.2f  H %.3f m", proj.easting, proj.northing, proj.orthometricHeight))
                                .font(.caption2)
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                        } else if let geo = gcp.geodetic {
                            Text(String(format: "%.6f°, %.6f°  H_ellip %.2f m", geo.latitude, geo.longitude, geo.ellipsoidalHeight))
                                .font(.caption2)
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                        }
                    }
                    Spacer()
                    if let res = gcp.residualMeters {
                        Text(String(format: "%.1fcm", res * 100.0))
                            .font(.caption.weight(.semibold))
                            .monospacedDigit()
                            .foregroundStyle(gcp.isOutlier ? .red : .teal)
                    }
                    Button {
                        editingGCP = gcp
                    } label: {
                        Image(systemName: "pencil.circle")
                            .font(.title3)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(10)
                .background(Color.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 12))
                .onTapGesture {
                    viewModel.focusOnControlPoint(gcp)
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.bottom, 24)
    }
}

struct GCPEditorSheet: View {
    @Environment(\.dismiss) private var dismiss
    @State private var label: String
    @State private var latText: String
    @State private var lonText: String
    @State private var heightText: String
    private let original: ControlPoint
    private let onSave: (ControlPoint) -> Void

    init(point: ControlPoint, onSave: @escaping (ControlPoint) -> Void) {
        self.original = point
        self.onSave = onSave
        self._label = State(initialValue: point.label)
        self._latText = State(initialValue: point.geodetic.map { String(format: "%.7f", $0.latitude) } ?? "")
        self._lonText = State(initialValue: point.geodetic.map { String(format: "%.7f", $0.longitude) } ?? "")
        self._heightText = State(initialValue: point.geodetic.map { String(format: "%.3f", $0.ellipsoidalHeight) } ?? "")
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("标靶信息") {
                    TextField("控制点名称", text: $label)
                }
                Section("真实大地坐标 (WGS84 / CGCS2000)") {
                    TextField("纬度 Latitude (°)", text: $latText).keyboardType(.decimalPad)
                    TextField("经度 Longitude (°)", text: $lonText).keyboardType(.decimalPad)
                    TextField("大地高 Ellipsoidal Height (m)", text: $heightText).keyboardType(.decimalPad)
                }
            }
            .navigationTitle("编辑控制点")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("保存") {
                        var updated = original
                        updated.label = label
                        if let lat = Double(latText), let lon = Double(lonText), let h = Double(heightText) {
                            updated.geodetic = GeodeticCoordinate(latitude: lat, longitude: lon, ellipsoidalHeight: h)
                        }
                        onSave(updated)
                        dismiss()
                    }
                }
            }
        }
    }
}

import SwiftUI
import JianshanDomain

/// On-demand sheet for Ground Control Point (GCP) georeferencing & RMSE verification.
struct CalibrationSheetView: View {
    @Environment(\.dismiss) private var dismiss
    let viewModel: ModelStudioViewModel
    let onEditGCP: (ControlPoint) -> Void
    let onPickOnSurface: () -> Void

    var body: some View {
        NavigationStack {
            List {
                Section("配准精度评估") {
                    HStack {
                        VStack(alignment: .leading, spacing: 3) {
                            Text("七参数均方根误差 (RMSE)")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            if let rmse = viewModel.calibration.transform?.rmseMeters {
                                Text(String(format: "± %.2f cm (%.4f m)", rmse * 100.0, rmse))
                                    .font(.title3.weight(.bold))
                                    .monospacedDigit()
                                    .foregroundStyle(rmse < 0.05 ? .green : .yellow)
                            } else {
                                Text("需至少 3 个有效控制点")
                                    .font(.subheadline)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        Spacer()
                        Button("解算高程") {
                            Task { await viewModel.solveGeoreferencing() }
                        }
                        .font(.subheadline.weight(.semibold))
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(Color.teal, in: Capsule())
                        .foregroundStyle(.black)
                        .disabled(viewModel.calibration.controlPoints.count < 3)
                    }
                }

                Section {
                    Button {
                        onPickOnSurface()
                    } label: {
                        Label("在 3D 地形表面点击添加控制点", systemImage: "mappin.and.ellipse")
                            .foregroundStyle(.teal)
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
                                    Text(String(format: "%.6f°, %.6f°  H %.2f m", geo.latitude, geo.longitude, geo.ellipsoidalHeight))
                                        .font(.caption2).monospacedDigit().foregroundStyle(.secondary)
                                } else {
                                    Text("点击编辑录入真实坐标或扫码导入")
                                        .font(.caption2).foregroundStyle(.orange)
                                }
                            }
                            Spacer()
                            if let res = gcp.residualMeters {
                                Text(String(format: "%.1fcm", res * 100.0))
                                    .font(.caption.weight(.semibold)).monospacedDigit()
                                    .foregroundStyle(gcp.isOutlier ? .red : .teal)
                            }
                            Button { onEditGCP(gcp) } label: {
                                Image(systemName: "pencil.circle").font(.title3).foregroundStyle(.secondary)
                            }
                            .buttonStyle(.plain)
                        }
                        .contentShape(Rectangle())
                        .onTapGesture {
                            viewModel.focusOnControlPoint(gcp)
                            dismiss()
                        }
                        .swipeActions {
                            Button("删除", role: .destructive) {
                                Task { await viewModel.deleteControlPoint(id: gcp.id) }
                            }
                        }
                    }
                } header: {
                    Text("控制点列表 (\(viewModel.calibration.controlPoints.count))")
                }
            }
            .navigationTitle("控制点与高程配准")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("完成") { dismiss() }
                }
            }
        }
    }
}

/// On-demand rebuild sheet opened from the `···` menu (never blocks completed models by default).
struct RebuildOptionsSheet: View {
    @Environment(\.dismiss) private var dismiss
    @Bindable var viewModel: ModelStudioViewModel

    var body: some View {
        NavigationStack {
            VStack(spacing: 18) {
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
                            .padding(.vertical, 12)
                            .background(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .fill(viewModel.selectedQuality == quality ? Color.teal.opacity(0.24) : Color.white.opacity(0.06))
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .strokeBorder(viewModel.selectedQuality == quality ? Color.teal : .clear, lineWidth: 1.2)
                            )
                        }
                        .buttonStyle(.plain)
                    }
                }

                Button {
                    dismiss()
                    viewModel.startReconstruction()
                } label: {
                    Text("开始重新重建")
                        .font(.headline)
                        .frame(maxWidth: .infinity)
                        .frame(height: 48)
                        .background(Color.teal, in: Capsule())
                        .foregroundStyle(.black)
                }
            }
            .padding(20)
            .navigationTitle("重建精度设置")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") { dismiss() }
                }
            }
        }
    }
}

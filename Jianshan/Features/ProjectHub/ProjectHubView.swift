import SwiftUI
import SwiftData
import UIKit
import JianshanDomain

public struct ProjectHubView: View {
    @Environment(\.modelContext) private var modelContext
    let container: DIContainer
    @State private var viewModel: ProjectHubViewModel
    @State private var activeCaptureProject: TerrainProject?
    @State private var activeStudioProject: TerrainProject?
    @State private var showingNewProjectSheet = false
    @State private var showingSettingsSheet = false

    private let columns = [
        GridItem(.adaptive(minimum: 165, maximum: 240), spacing: 16)
    ]

    public init(container: DIContainer) {
        self.container = container
        self._viewModel = State(initialValue: ProjectHubViewModel(
            projectStore: container.projectStore,
            synchronizer: container.indexSynchronizer
        ))
    }

    public var body: some View {
        NavigationStack {
            ZStack(alignment: .bottomLeading) {
                Color(red: 0.05, green: 0.06, blue: 0.08)
                    .ignoresSafeArea()

                ScrollView {
                    if viewModel.projects.isEmpty && !viewModel.isLoading {
                        emptyStateView
                    } else {
                        LazyVGrid(columns: columns, spacing: 16) {
                            ForEach(viewModel.projects) { project in
                                ProjectCardView(
                                    project: project,
                                    thumbnailURL: viewModel.thumbnailPaths[project.id],
                                    onOpenStudio: { activeStudioProject = project },
                                    onResumeCapture: { activeCaptureProject = project },
                                    onClearCache: { Task { await viewModel.clearCache(for: project) } },
                                    onDelete: { Task { await viewModel.deleteProject(project, modelContext: modelContext) } }
                                )
                            }
                        }
                        .padding(.horizontal, 16)
                        .padding(.top, 12)
                        .padding(.bottom, 100)
                    }
                }

                Button {
                    Task {
                        if let created = await viewModel.createNewProject(
                            name: "",
                            crs: container.configuration.defaultCRS,
                            modelContext: modelContext
                        ) {
                            activeCaptureProject = created
                        }
                    }
                } label: {
                    Label("新建扫描", systemImage: "viewfinder.circle.fill")
                        .font(.headline)
                        .foregroundStyle(.white)
                        .padding(.horizontal, 22)
                        .padding(.vertical, 15)
                        .background(.ultraThinMaterial, in: Capsule())
                        .overlay(
                            Capsule()
                                .strokeBorder(Color.teal.opacity(0.65), lineWidth: 1.2)
                        )
                        .shadow(color: .black.opacity(0.45), radius: 14, y: 6)
                }
                .padding(.leading, 20)
                .padding(.bottom, 24)
            }
            .navigationTitle("见山")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    HStack(spacing: 14) {
                        Button {
                            showingSettingsSheet = true
                        } label: {
                            Image(systemName: "slider.horizontal.3")
                        }
                        Button {
                            Task { await viewModel.loadProjects(modelContext: modelContext) }
                        } label: {
                            Image(systemName: "arrow.clockwise")
                        }
                    }
                }
            }
            .task {
                await viewModel.loadProjects(modelContext: modelContext)
            }
            .sheet(isPresented: $showingSettingsSheet) {
                RTKSettingsSheet(config: container.configuration)
            }
            .sheet(isPresented: $showingNewProjectSheet) {
                NewProjectSheet { name, crs in
                    Task {
                        if let created = await viewModel.createNewProject(name: name, crs: crs, modelContext: modelContext) {
                            activeCaptureProject = created
                        }
                    }
                }
                .presentationDetents([.medium])
            }
            .fullScreenCover(item: $activeCaptureProject, onDismiss: {
                Task { await viewModel.loadProjects(modelContext: modelContext) }
            }) { project in
                CaptureHUDView(
                    container: container,
                    project: project,
                    onFinishToStudio: { updated in
                        activeCaptureProject = nil
                        activeStudioProject = updated
                    }
                )
            }
            .fullScreenCover(item: $activeStudioProject, onDismiss: {
                Task { await viewModel.loadProjects(modelContext: modelContext) }
            }) { project in
                ModelStudioView(container: container, project: project)
            }
        }
    }

    private var emptyStateView: some View {
        VStack(spacing: 14) {
            Image(systemName: "mountain.2.fill")
                .font(.system(size: 52))
                .foregroundStyle(.teal.gradient)
            Text("还没有地形扫描项目")
                .font(.title3.weight(.semibold))
            Text("点击左下角「新建扫描」，使用相机围绕目标地形缓步采集关键帧。")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 36)
        }
        .frame(maxWidth: .infinity)
        .padding(.top, 140)
    }
}

struct NewProjectSheet: View {
    @Environment(\.dismiss) private var dismiss
    @State private var name = ""
    @State private var useCGCS2000 = true
    @State private var zone = 39
    @State private var isNorthern = true
    let onCreate: (String, CoordinateReferenceSystem) -> Void

    var body: some View {
        NavigationStack {
            Form {
                Section("项目名称") {
                    TextField("留空自动按时间命名", text: $name)
                }
                Section("目标工程坐标系") {
                    Picker("基准", selection: $useCGCS2000) {
                        Text("CGCS2000 3°带高斯-克吕格").tag(true)
                        Text("WGS84 / UTM 投影").tag(false)
                    }
                    Stepper("投影带号：\(zone)", value: $zone, in: useCGCS2000 ? 25...45 : 1...60)
                    if !useCGCS2000 {
                        Toggle("北半球 (N)", isOn: $isNorthern)
                    }
                }
            }
            .navigationTitle("新建扫描项目")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("开始采集") {
                        let crs: CoordinateReferenceSystem = useCGCS2000
                            ? .cgcs2000GaussKruger3(zone: zone)
                            : .wgs84UTM(zone: zone, isNorthern: isNorthern)
                        onCreate(name, crs)
                        dismiss()
                    }
                }
            }
        }
    }
}

struct ProjectCardView: View {
    let project: TerrainProject
    let thumbnailURL: URL?
    let onOpenStudio: () -> Void
    let onResumeCapture: () -> Void
    let onClearCache: () -> Void
    let onDelete: () -> Void

    var body: some View {
        Button(action: onOpenStudio) {
            VStack(alignment: .leading, spacing: 10) {
                ZStack(alignment: .topTrailing) {
                    Group {
                        if let thumbnailURL, let uiImage = UIImage(contentsOfFile: thumbnailURL.path) {
                            Image(uiImage: uiImage)
                                .resizable()
                                .scaledToFill()
                        } else {
                            LinearGradient(
                                colors: [Color(red: 0.10, green: 0.24, blue: 0.34), Color(red: 0.14, green: 0.33, blue: 0.26)],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                            .overlay {
                                Image(systemName: "map.fill")
                                    .font(.system(size: 32))
                                    .foregroundStyle(.white.opacity(0.28))
                            }
                        }
                    }
                    .frame(height: 112)
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))

                    Text(project.accuracyStatus.badgeText)
                        .font(.caption2.weight(.semibold))
                        .monospacedDigit()
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(.ultraThinMaterial, in: Capsule())
                        .padding(8)
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text(project.name)
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.primary)
                        .lineLimit(1)

                    HStack {
                        Label("\(project.frameCount) 帧", systemImage: "camera")
                        Spacer()
                        Text(ByteCountFormatter.string(fromByteCount: project.rawCacheBytes, countStyle: .file))
                    }
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)

                    Text(project.updatedAt, style: .date)
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                }
                .padding(.horizontal, 4)
            }
            .padding(10)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .strokeBorder(.white.opacity(0.08), lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
        .contextMenu {
            Button("进入 3D 工作台", systemImage: "cube.transparent", action: onOpenStudio)
            Button("断点续扫", systemImage: "camera.viewfinder", action: onResumeCapture)
            Button("清理原始图像缓存", systemImage: "trash.slash", action: onClearCache)
            Divider()
            Button("删除项目", systemImage: "trash", role: .destructive, action: onDelete)
        }
    }
}

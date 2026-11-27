import SwiftUI
import JianshanDomain

public struct ProjectHubView: View {
    let container: DIContainer
    @State private var viewModel: ProjectHubViewModel
    @State private var activeCaptureProject: TerrainProject?
    @State private var activeStudioProject: TerrainProject?
    @State private var showingNewProjectAlert = false
    @State private var newProjectName = ""

    private let columns = [
        GridItem(.adaptive(minimum: 165, maximum: 240), spacing: 16)
    ]

    public init(container: DIContainer) {
        self.container = container
        self._viewModel = State(initialValue: ProjectHubViewModel(
            projectStore: container.projectStore,
            defaultCRS: container.configuration.defaultCRS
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
                                    onOpenStudio: { activeStudioProject = project },
                                    onResumeCapture: { activeCaptureProject = project },
                                    onClearCache: { Task { await viewModel.clearCache(for: project) } },
                                    onDelete: { Task { await viewModel.deleteProject(project) } }
                                )
                            }
                        }
                        .padding(.horizontal, 16)
                        .padding(.top, 12)
                        .padding(.bottom, 100)
                    }
                }

                // Bottom-left primary floating "新建扫描" button (HIG glassmorphism capsule)
                Button {
                    newProjectName = ""
                    showingNewProjectAlert = true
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
                    Button {
                        Task { await viewModel.loadProjects() }
                    } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                }
            }
            .task {
                await viewModel.loadProjects()
            }
            .alert("新建地形扫描项目", isPresented: $showingNewProjectAlert) {
                TextField("项目名称（留空自动命名）", text: $newProjectName)
                Button("取消", role: .cancel) {}
                Button("开始采集") {
                    Task {
                        if let created = await viewModel.createNewProject(name: newProjectName) {
                            activeCaptureProject = created
                        }
                    }
                }
            }
            .fullScreenCover(item: $activeCaptureProject, onDismiss: {
                Task { await viewModel.loadProjects() }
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
                Task { await viewModel.loadProjects() }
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

struct ProjectCardView: View {
    let project: TerrainProject
    let onOpenStudio: () -> Void
    let onResumeCapture: () -> Void
    let onClearCache: () -> Void
    let onDelete: () -> Void

    var body: some View {
        Button(action: onOpenStudio) {
            VStack(alignment: .leading, spacing: 10) {
                ZStack(alignment: .topTrailing) {
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .fill(
                            LinearGradient(
                                colors: [Color(red: 0.10, green: 0.24, blue: 0.34), Color(red: 0.14, green: 0.33, blue: 0.26)],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                        )
                        .frame(height: 112)
                        .overlay {
                            Image(systemName: "map.fill")
                                .font(.system(size: 32))
                                .foregroundStyle(.white.opacity(0.28))
                        }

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

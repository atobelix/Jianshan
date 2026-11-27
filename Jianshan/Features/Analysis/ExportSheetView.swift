import SwiftUI
import JianshanDomain

public struct ExportSheetView: View {
    @Environment(\.dismiss) private var dismiss
    let viewModel: ModelStudioViewModel

    public var body: some View {
        NavigationStack {
            List {
                Section("选择测绘交付格式") {
                    ForEach(ElevationExportFormat.allCases) { format in
                        Button {
                            Task { await viewModel.exportDeliverable(format: format) }
                        } label: {
                            HStack {
                                Text(format.displayName)
                                Spacer()
                                Image(systemName: "arrow.down.doc")
                                    .foregroundStyle(.teal)
                            }
                        }
                    }
                }

                if let url = viewModel.exportedFileURL {
                    Section("已生成文件") {
                        ShareLink(item: url) {
                            Label("分享 / 保存 \(url.lastPathComponent)", systemImage: "square.and.arrow.up")
                                .foregroundStyle(.teal)
                        }
                    }
                }
            }
            .navigationTitle("导出高程成果")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("关闭") { dismiss() }
                }
            }
        }
    }
}

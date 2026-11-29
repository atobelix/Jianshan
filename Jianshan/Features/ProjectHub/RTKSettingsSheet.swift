import SwiftUI
import JianshanDomain
import ReconstructionEngine

/// Clean settings sheet for external RTK receivers (Plan B), Core ML ANE depth status,
/// and optional Cloud/Workstation COLMAP server.
public struct RTKSettingsSheet: View {
    @Environment(\.dismiss) private var dismiss
    @Bindable var config: AppConfiguration
    @State private var portText: String

    public init(config: AppConfiguration) {
        self.config = config
        self._portText = State(initialValue: String(config.tcpPort))
    }

    public var body: some View {
        NavigationStack {
            Form {
                Section("端侧空间重建引擎 (Metal / MLX)") {
                    HStack {
                        Text("纯视觉 BA + MVS + 3DGS")
                        Spacer()
                        Text("已就绪 (iOS 18 Metal)")
                            .font(.caption)
                            .foregroundStyle(.teal)
                    }
                }

                Section("外置 RTK / GNSS 接收机（方案 B）") {
                    Picker("定位输入源", selection: $config.gnssSourceKind) {
                        ForEach(GNSSSourceKind.allCases) { kind in
                            Text(kind.displayName).tag(kind)
                        }
                    }
                    if config.gnssSourceKind == .tcpRTK {
                        TextField("主机 IP（如 192.168.43.1）", text: $config.tcpHost)
                            .keyboardType(.URL)
                            .autocorrectionDisabled()
                        TextField("TCP 端口", text: $portText)
                            .keyboardType(.numberPad)
                    }
                }

                Section("大区域协同建模（可选）") {
                    Toggle("启用电脑端 / 云端 COLMAP 引擎", isOn: $config.enableCloudCOLMAP)
                    if config.enableCloudCOLMAP {
                        TextField("服务地址 (如 http://192.168.1.10:8000)", text: $config.cloudCOLMAPEndpoint)
                            .keyboardType(.URL)
                            .autocorrectionDisabled()
                    }
                }
            }
            .navigationTitle("设置")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("保存") {
                        if let p = UInt16(portText) {
                            config.tcpPort = p
                        }
                        config.persist()
                        dismiss()
                    }
                }
            }
        }
    }
}

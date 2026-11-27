import SwiftUI
import JianshanDomain

/// Settings sheet for configuring Plan B RTK/GNSS data sources and optional Cloud COLMAP server.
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
                Section("RTK / GNSS 数据源（方案 B 扩展）") {
                    Toggle("采集界面显示 RTK 状态胶囊", isOn: $config.showRTKStatusCapsule)
                    Picker("定位输入源", selection: $config.gnssSourceKind) {
                        ForEach(GNSSSourceKind.allCases) { kind in
                            Text(kind.rawValue).tag(kind)
                        }
                    }
                    if config.gnssSourceKind == .tcpRTK {
                        TextField("安卓热点 / RTKLIB 主机 IP", text: $config.tcpHost)
                            .keyboardType(.URL)
                            .autocorrectionDisabled()
                        TextField("TCP 端口", text: $portText)
                            .keyboardType(.numberPad)
                    }
                }

                Section("摄影建模引擎") {
                    Toggle("启用云端 COLMAP 重建服务", isOn: $config.enableCloudCOLMAP)
                    if config.enableCloudCOLMAP {
                        TextField("服务地址 (如 http://192.168.1.10:8000)", text: $config.cloudCOLMAPEndpoint)
                            .keyboardType(.URL)
                            .autocorrectionDisabled()
                    }
                }
            }
            .navigationTitle("采集与引擎设置")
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

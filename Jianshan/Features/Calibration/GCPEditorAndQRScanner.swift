import SwiftUI
import AVFoundation
import JianshanDomain
import GeodesyEngine

/// Editor sheet for a single Ground Control Point: supports manual coordinate entry,
/// one-tap live RTK coordinate capture, and QR code coordinate import.
struct GCPEditorSheet: View {
    @Environment(\.dismiss) private var dismiss
    @State private var label: String
    @State private var latText: String
    @State private var lonText: String
    @State private var heightText: String
    @State private var showingQRScanner = false
    @State private var scanError: String?

    private let original: ControlPoint
    private let latestGNSS: GNSSCoordinate?
    private let onSave: (ControlPoint) -> Void

    init(
        point: ControlPoint,
        latestGNSS: GNSSCoordinate?,
        onSave: @escaping (ControlPoint) -> Void
    ) {
        self.original = point
        self.latestGNSS = latestGNSS
        self.onSave = onSave
        self._label = State(initialValue: point.label)
        self._latText = State(initialValue: point.geodetic.map { String(format: "%.7f", $0.latitude) } ?? "")
        self._lonText = State(initialValue: point.geodetic.map { String(format: "%.7f", $0.longitude) } ?? "")
        self._heightText = State(initialValue: point.geodetic.map { String(format: "%.3f", $0.ellipsoidalHeight) } ?? "")
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("标靶信息与局部 3D 坐标") {
                    TextField("控制点名称", text: $label)
                    if original.localPosition.count == 3 {
                        Text(String(format: "局部模型坐标：(%.3f, %.3f, %.3f)", original.localPosition[0], original.localPosition[1], original.localPosition[2]))
                            .font(.caption)
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                    }
                }

                Section("快捷获取坐标") {
                    if let gnss = latestGNSS {
                        Button {
                            latText = String(format: "%.7f", gnss.latitude)
                            lonText = String(format: "%.7f", gnss.longitude)
                            heightText = String(format: "%.3f", gnss.ellipsoidalHeight)
                        } label: {
                            Label("读取当前 RTK 坐标（\(gnss.fixQuality.displayLabel)）", systemImage: "antenna.radiowaves.left.and.right")
                                .foregroundStyle(.teal)
                        }
                    }

                    Button {
                        showingQRScanner = true
                    } label: {
                        Label("扫描控制点二维码导入", systemImage: "qrcode.viewfinder")
                            .foregroundStyle(.teal)
                    }

                    if let scanError {
                        Text(scanError).font(.caption).foregroundStyle(.red)
                    }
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
            .sheet(isPresented: $showingQRScanner) {
                QRScannerSheet { rawCode in
                    let parser = QRCoordinateParser()
                    if let parsed = parser.parse(rawCode) {
                        label = parsed.label
                        latText = String(format: "%.7f", parsed.geodetic.latitude)
                        lonText = String(format: "%.7f", parsed.geodetic.longitude)
                        heightText = String(format: "%.3f", parsed.geodetic.ellipsoidalHeight)
                        scanError = nil
                    } else {
                        scanError = "二维码格式无法识别，支持 JSON / geo: / CSV（名称,纬度,经度,大地高）。"
                    }
                    showingQRScanner = false
                }
            }
        }
    }
}

/// Real AVFoundation camera QR code scanner for importing GCP coordinates.
struct QRScannerSheet: UIViewControllerRepresentable {
    let onScanned: (String) -> Void

    func makeUIViewController(context: Context) -> QRScannerViewController {
        let vc = QRScannerViewController()
        vc.onScanned = onScanned
        return vc
    }

    func updateUIViewController(_ uiViewController: QRScannerViewController, context: Context) {}
}

final class QRScannerViewController: UIViewController, AVCaptureMetadataOutputObjectsDelegate {
    var onScanned: ((String) -> Void)?
    private let session = AVCaptureSession()
    private var didDeliver = false

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .black

        guard let device = AVCaptureDevice.default(for: .video),
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else {
            return
        }
        session.addInput(input)

        let output = AVCaptureMetadataOutput()
        guard session.canAddOutput(output) else { return }
        session.addOutput(output)
        output.setMetadataObjectsDelegate(self, queue: .main)
        output.metadataObjectTypes = [.qr]

        let preview = AVCaptureVideoPreviewLayer(session: session)
        preview.frame = view.layer.bounds
        preview.videoGravity = .resizeAspectFill
        view.layer.addSublayer(preview)

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            self?.session.startRunning()
        }
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        if session.isRunning {
            session.stopRunning()
        }
    }

    func metadataOutput(
        _ output: AVCaptureMetadataOutput,
        didOutput metadataObjects: [AVMetadataObject],
        from connection: AVCaptureConnection
    ) {
        guard !didDeliver,
              let obj = metadataObjects.first as? AVMetadataMachineReadableCodeObject,
              let value = obj.stringValue else {
            return
        }
        didDeliver = true
        session.stopRunning()
        onScanned?(value)
    }
}

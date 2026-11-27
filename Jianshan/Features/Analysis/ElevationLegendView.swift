import SwiftUI
import JianshanDomain

/// Floating vertical hypsometric elevation legend and real-time contour interval selector.
public struct ElevationLegendView: View {
    let minElevation: Float
    let maxElevation: Float
    @Binding var contourInterval: Float
    @Binding var showContours: Bool
    let onChange: () -> Void

    private let presets: [Float] = [0.1, 0.5, 1.0]

    public var body: some View {
        VStack(spacing: 10) {
            Text(String(format: "%.1fm", maxElevation))
                .font(.caption2.weight(.semibold))
                .monospacedDigit()

            RoundedRectangle(cornerRadius: 6)
                .fill(
                    LinearGradient(
                        colors: [
                            Color(red: 0.95, green: 0.96, blue: 0.97),
                            Color(red: 0.62, green: 0.38, blue: 0.22),
                            Color(red: 0.86, green: 0.80, blue: 0.38),
                            Color(red: 0.24, green: 0.62, blue: 0.42),
                            Color(red: 0.11, green: 0.36, blue: 0.65)
                        ],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                )
                .frame(width: 14, height: 130)

            Text(String(format: "%.1fm", minElevation))
                .font(.caption2.weight(.semibold))
                .monospacedDigit()

            Divider().frame(width: 28)

            Button {
                showContours.toggle()
                onChange()
            } label: {
                Image(systemName: showContours ? "line.3.horizontal.decrease.circle.fill" : "line.3.horizontal.decrease.circle")
                    .font(.body)
                    .foregroundStyle(showContours ? .teal : .secondary)
            }

            VStack(spacing: 4) {
                ForEach(presets, id: \.self) { step in
                    Button {
                        contourInterval = step
                        onChange()
                    } label: {
                        Text(String(format: "%.1f", step))
                            .font(.caption2.weight(.semibold))
                            .monospacedDigit()
                            .frame(width: 34, height: 22)
                            .background(
                                Capsule()
                                    .fill(abs(contourInterval - step) < 0.01 ? Color.teal : Color.white.opacity(0.08))
                            )
                            .foregroundStyle(abs(contourInterval - step) < 0.01 ? .black : .white)
                    }
                }
            }
        }
        .padding(.vertical, 12)
        .padding(.horizontal, 8)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .foregroundStyle(.white)
    }
}

/// Floating callout bubble displaying the tapped terrain surface's (E, N, H) reading.
public struct ElevationProbeBubble: View {
    let reading: ElevationProbeReading
    let onDismiss: () -> Void

    public var body: some View {
        HStack(spacing: 12) {
            Image(systemName: "scope")
                .foregroundStyle(.teal)
            VStack(alignment: .leading, spacing: 2) {
                Text(reading.isCalibrated ? "高程探针（绝对海拔）" : "高程探针（局部坐标）")
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.secondary)
                Text(String(format: "E: %.3f  N: %.3f", reading.easting, reading.northing))
                    .font(.caption)
                    .monospacedDigit()
                Text(String(format: "H: %.3f m", reading.orthometricHeight))
                    .font(.subheadline.weight(.bold))
                    .monospacedDigit()
                    .foregroundStyle(.teal)
            }
            Button(action: onDismiss) {
                Image(systemName: "xmark.circle.fill")
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .foregroundStyle(.white)
    }
}

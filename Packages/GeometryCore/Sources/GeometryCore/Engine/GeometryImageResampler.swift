// SPDX-License-Identifier: Apache-2.0
// Adapted from Splatelier (https://github.com/shuta-ochiai/Splatelier)

import Foundation
import MLX
import Synchronization

/// Pinhole camera intrinsics in pixels.
public typealias Intrinsics = (fx: Float, fy: Float, cx: Float, cy: Float)

/// GPU area-resampling helper used by ORB pyramid extraction and coarse-to-fine downscaling.
public enum GeometryImageResampler {

    /// Area resampling by the rational ratio `num / den` (`outputDim = (srcDim / den) * num`).
    /// Accepts `uint8` or `float32` `[H, W, C]` tensors; returns `float32` in `[0, 1]`.
    public static func resampleRational(_ img: MLXArray, num: Int, den: Int) -> MLXArray {
        if num >= den {
            return img.dtype == .uint8 ? img.asType(.float32) / 255.0 : img
        }
        let h = img.shape[0]
        let w = img.shape[1]
        let hC = (h / den) * den
        let wC = (w / den) * den
        let cropped = (hC == h && wC == w) ? img : img[0..<hC, 0..<wC, 0...]
        return areaResampler(num: num, den: den)([cropped])[0]
    }

    private static let areaResamplers = Mutex<[Int: @Sendable ([MLXArray]) -> [MLXArray]]>([:])

    private static func areaResampler(num: Int, den: Int) -> @Sendable ([MLXArray]) -> [MLXArray] {
        areaResamplers.withLock { cache in
            let key = (num << 16) | den
            if let existing = cache[key] { return existing }
            let weights = areaWeight(den: den, num: num).asArray(Float.self)
            @Sendable func blend(_ phases: [MLXArray], _ j: Int) -> MLXArray {
                var out: MLXArray?
                for (i, phase) in phases.enumerated() where weights[i * num + j] != 0 {
                    let term = phase * weights[i * num + j]
                    out = out.map { $0 + term } ?? term
                }
                return out!
            }
            let compiled = compile { (x: [MLXArray]) -> [MLXArray] in
                let img = x[0]
                let hC = img.shape[0]
                let wC = img.shape[1]
                let c = img.shape[2]
                let kH = hC / den
                let kW = wC / den
                let src = img.asType(.float32)
                let byCol = src.reshaped([hC, kW, den, c])
                let colPhases = (0..<den).map { byCol[0..., 0..., $0, 0...] }
                let wide = MLX.stacked((0..<num).map { blend(colPhases, $0) }, axis: 2)
                    .reshaped([hC, kW * num, c])
                let byRow = wide.reshaped([kH, den, kW * num, c])
                let rowPhases = (0..<den).map { byRow[0..., $0] }
                let out = MLX.stacked((0..<num).map { blend(rowPhases, $0) }, axis: 1)
                    .reshaped([kH * num, kW * num, c])
                return [img.dtype == .uint8 ? out / 255.0 : out]
            }
            cache[key] = compiled
            return compiled
        }
    }

    static func areaWeight(den: Int, num: Int) -> MLXArray {
        let cell = Float(den) / Float(num)
        var w = [Float](repeating: 0, count: den * num)
        for j in 0..<num {
            let lo = Float(j) * cell
            let hi = Float(j + 1) * cell
            for i in 0..<den {
                let overlap = max(0, min(hi, Float(i + 1)) - max(lo, Float(i)))
                w[i * num + j] = overlap / cell
            }
        }
        return MLXArray(w, [den, num])
    }
}

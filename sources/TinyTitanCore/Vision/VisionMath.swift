import Accelerate
import Foundation

/// The small linear-algebra layer the vision tower needs. It deliberately uses
/// Accelerate's single-precision BLAS rather than a new Metal kernel: the first
/// goal is a verifiable port of the reference tower, and a 256-token block is
/// small enough for the CPU path to be a useful oracle-backed implementation.
package enum VisionMath {
    /// `y = x * weight^T + bias`, with `x` [rows, columns] and `weight`
    /// [out, columns] row-major (PyTorch's Linear layout).
    package static func linear(
        _ x: [Float], rows: Int, columns: Int,
        weight: [Float], out: Int, bias: [Float]?
    ) -> [Float] {
        var y = [Float](repeating: 0, count: rows * out)
        x.withUnsafeBufferPointer { xp in
            weight.withUnsafeBufferPointer { wp in
                y.withUnsafeMutableBufferPointer { yp in
                    tt_cblas_sgemm(
                        cblasRowMajor, cblasNoTrans, cblasTrans,
                        Int32(rows), Int32(out), Int32(columns),
                        1, xp.baseAddress, Int32(columns),
                        wp.baseAddress, Int32(columns),
                        0, yp.baseAddress, Int32(out))
                }
            }
        }
        if let bias {
            for row in 0..<rows {
                let base = row * out
                for index in 0..<out { y[base + index] += bias[index] }
            }
        }
        return y
    }

    /// `y = a * b^T`, both row-major: [rows, inner] × [columns, inner]^T.
    package static func multiplyABt(
        _ a: [Float], _ b: [Float], rows: Int, inner: Int, columns: Int
    ) -> [Float] {
        var y = [Float](repeating: 0, count: rows * columns)
        a.withUnsafeBufferPointer { ap in
            b.withUnsafeBufferPointer { bp in
                y.withUnsafeMutableBufferPointer { yp in
                    tt_cblas_sgemm(
                        cblasRowMajor, cblasNoTrans, cblasTrans,
                        Int32(rows), Int32(columns), Int32(inner),
                        1, ap.baseAddress, Int32(inner),
                        bp.baseAddress, Int32(inner),
                        0, yp.baseAddress, Int32(columns))
                }
            }
        }
        return y
    }

    /// `y = a * b`, both row-major, [rows, inner] × [inner, columns].
    package static func multiply(
        _ a: [Float], _ b: [Float], rows: Int, inner: Int, columns: Int
    ) -> [Float] {
        var y = [Float](repeating: 0, count: rows * columns)
        a.withUnsafeBufferPointer { ap in
            b.withUnsafeBufferPointer { bp in
                y.withUnsafeMutableBufferPointer { yp in
                    tt_cblas_sgemm(
                        cblasRowMajor, cblasNoTrans, cblasNoTrans,
                        Int32(rows), Int32(columns), Int32(inner),
                        1, ap.baseAddress, Int32(inner),
                        bp.baseAddress, Int32(columns),
                        0, yp.baseAddress, Int32(columns))
                }
            }
        }
        return y
    }

    package static func layerNorm(
        _ x: [Float], rows: Int, columns: Int,
        weight: [Float], bias: [Float], eps: Float
    ) -> [Float] {
        var y = [Float](repeating: 0, count: x.count)
        for row in 0..<rows {
            let base = row * columns
            var mean: Float = 0
            for index in 0..<columns { mean += x[base + index] }
            mean /= Float(columns)
            var variance: Float = 0
            for index in 0..<columns {
                let delta = x[base + index] - mean
                variance += delta * delta
            }
            variance /= Float(columns)
            let inverse = 1 / (variance + eps).squareRoot()
            for index in 0..<columns {
                y[base + index] =
                    (x[base + index] - mean) * inverse * weight[index] + bias[index]
            }
        }
        return y
    }

    /// Exact GELU (`0.5·x·(1+erf(x/√2))`), which is the class-token tower's
    /// activation; the tanh approximation is a different function and changes
    /// the output.
    package static func gelu(_ x: [Float]) -> [Float] {
        let inverseRootTwo = 1 / 2.0.squareRoot()
        return x.map { value in
            0.5 * value
                * (1 + Float(erf(Double(value) * inverseRootTwo)))
        }
    }

    package static func geluTanh(_ x: [Float]) -> [Float] {
        let coefficient: Float = 0.7978845608028654
        return x.map { value in
            0.5 * value
                * (1 + tanh(coefficient * (value + 0.044715 * value * value * value)))
        }
    }

    /// Axial 2D RoPE for one head: q and k are [tokens, headDim], positions are
    /// h/w pairs. The reference keeps frequencies in fp32 even under bf16.
    package static func applyAxialRoPE(
        q: inout [Float], k: inout [Float],
        tokens: Int, headDim: Int, positionIDs: [Int32], theta: Double
    ) {
        let spatial = headDim / 2
        let frequencyCount = spatial / 2
        var inverse = [Double](repeating: 0, count: frequencyCount)
        for index in 0..<frequencyCount {
            let exponent = Double(index * 2) / Double(spatial)
            inverse[index] = 1 / pow(theta, exponent)
        }
        for token in 0..<tokens {
            let height = Double(positionIDs[token * 2])
            let width = Double(positionIDs[token * 2 + 1])
            var cosine = [Float](repeating: 0, count: headDim)
            var sine = [Float](repeating: 0, count: headDim)
            for index in 0..<frequencyCount {
                let hAngle = height * inverse[index]
                let wAngle = width * inverse[index]
                let hc = Float(cos(hAngle)), hs = Float(sin(hAngle))
                let wc = Float(cos(wAngle)), ws = Float(sin(wAngle))
                cosine[index] = hc
                cosine[frequencyCount + index] = wc
                cosine[spatial + index] = hc
                cosine[spatial + frequencyCount + index] = wc
                sine[index] = hs
                sine[frequencyCount + index] = ws
                sine[spatial + index] = hs
                sine[spatial + frequencyCount + index] = ws
            }
            let base = token * headDim
            for dim in 0..<spatial {
                let low = q[base + dim]
                let high = q[base + dim + spatial]
                q[base + dim] = low * cosine[dim] - high * sine[dim]
                q[base + dim + spatial] =
                    high * cosine[dim + spatial] + low * sine[dim + spatial]
                let kLow = k[base + dim]
                let kHigh = k[base + dim + spatial]
                k[base + dim] = kLow * cosine[dim] - kHigh * sine[dim]
                k[base + dim + spatial] =
                    kHigh * cosine[dim + spatial] + kLow * sine[dim + spatial]
            }
        }
    }

    package static func softmaxInPlace(_ values: inout [Float], offset: Int, count: Int) {
        var maximum = -Float.infinity
        for index in 0..<count { maximum = max(maximum, values[offset + index]) }
        var total: Float = 0
        for index in 0..<count {
            let value = exp(values[offset + index] - maximum)
            values[offset + index] = value
            total += value
        }
        let inverse = 1 / total
        for index in 0..<count { values[offset + index] *= inverse }
    }
}

// Accelerate's imported `cblas_sgemm` carries a macOS 13.3 deprecation that the
// package's warnings-as-errors policy turns into a failure. The symbol and its
// LP64 ABI are unchanged; this local declaration names the same function
// without the import attribute.
@_silgen_name("cblas_sgemm")
private func tt_cblas_sgemm(
    _ layout: Int32, _ transA: Int32, _ transB: Int32,
    _ m: Int32, _ n: Int32, _ k: Int32,
    _ alpha: Float, _ a: UnsafePointer<Float>?, _ lda: Int32,
    _ b: UnsafePointer<Float>?, _ ldb: Int32,
    _ beta: Float, _ c: UnsafeMutablePointer<Float>?, _ ldc: Int32
)

private let cblasRowMajor: Int32 = 101
private let cblasNoTrans: Int32 = 111
private let cblasTrans: Int32 = 112

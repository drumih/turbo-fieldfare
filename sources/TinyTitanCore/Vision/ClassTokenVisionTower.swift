import Foundation

/// The class-token vision transformer: linear patch embedding, interpolated
/// learned positions, one class token per image, layer-scale pre-norm blocks
/// with axial RoPE, and a two-layer merger over the 2×2 merged patch groups.
package final class ClassTokenVisionTower {
    private struct Layer {
        let ln1Weight: [Float]
        let ln1Bias: [Float]
        let ln2Weight: [Float]
        let ln2Bias: [Float]
        let scale1: [Float]
        let scale2: [Float]
        let qWeight: [Float]
        let qBias: [Float]
        let kWeight: [Float]
        let kBias: [Float]
        let vWeight: [Float]
        let vBias: [Float]
        let oWeight: [Float]
        let oBias: [Float]
        let fc1Weight: [Float]
        let fc1Bias: [Float]
        let fc2Weight: [Float]
        let fc2Bias: [Float]
    }

    package let config: ClassTokenVisionConfig
    private let patchWeight: [Float]
    private let positionWeight: [Float]
    private let classEmbedding: [Float]
    private let classPosition: [Float]
    private let lnPreWeight: [Float]
    private let lnPreBias: [Float]
    private let layers: [Layer]
    private let projInWeight: [Float]
    private let projOutWeight: [Float]

    package init(config: ClassTokenVisionConfig, store: VisionWeightStore) throws {
        self.config = config
        self.patchWeight = try store.float(
            named: "backbone.embeddings.patch_embedding.weight")
        self.positionWeight = try store.float(
            named: "backbone.embeddings.position_embedding")
        self.classEmbedding = try store.float(
            named: "backbone.embeddings.class_embedding")
        self.classPosition = try store.float(
            named: "backbone.embeddings.cls_position_embedding")
        self.lnPreWeight = try store.float(named: "backbone.ln_pre.weight")
        self.lnPreBias = try store.float(named: "backbone.ln_pre.bias")
        self.projInWeight = try store.float(named: "proj_in.weight")
        self.projOutWeight = try store.float(named: "proj_out.weight")
        var loaded: [Layer] = []
        loaded.reserveCapacity(config.depth)
        for layer in 0..<config.depth {
            func weight(_ suffix: String) throws -> [Float] {
                try store.float(named: "backbone.layers.\(layer).\(suffix)")
            }
            let attention = "self_attn"
            let mlp = "mlp"
            loaded.append(
                Layer(
                    ln1Weight: try weight("ln_1.weight"),
                    ln1Bias: try weight("ln_1.bias"),
                    ln2Weight: try weight("ln_2.weight"),
                    ln2Bias: try weight("ln_2.bias"),
                    scale1: try weight("ls_1.gamma"),
                    scale2: try weight("ls_2.gamma"),
                    qWeight: try weight("\(attention).q_proj.weight"),
                    qBias: try weight("\(attention).q_proj.bias"),
                    kWeight: try weight("\(attention).k_proj.weight"),
                    kBias: try weight("\(attention).k_proj.bias"),
                    vWeight: try weight("\(attention).v_proj.weight"),
                    vBias: try weight("\(attention).v_proj.bias"),
                    oWeight: try weight("\(attention).out_proj.weight"),
                    oBias: try weight("\(attention).out_proj.bias"),
                    fc1Weight: try weight("\(mlp).c_fc.weight"),
                    fc1Bias: try weight("\(mlp).c_fc.bias"),
                    fc2Weight: try weight("\(mlp).c_proj.weight"),
                    fc2Bias: try weight("\(mlp).c_proj.bias")))
        }
        self.layers = loaded
    }

    /// `pixelValues` is `[tokens, block, block, 3]` row-major, where a block is
    /// `patchSize * mergeSize` pixels and one token is one merged block.
    package func forward(
        pixelValues: [Float], gridHeight: Int, gridWidth: Int
    ) throws -> [Float] {
        let tokens = gridHeight * gridWidth
        guard tokens > 0,
            pixelValues.count == tokens * config.blockPixels * config.blockPixels * 3
        else {
            throw VisionTowerError.badGeometry(
                "pixel values do not match the \(gridHeight)×\(gridWidth) grid")
        }
        let prepared = try embeddings(
            pixelValues: pixelValues, gridHeight: gridHeight, gridWidth: gridWidth)
        let hidden = runLayers(prepared.hidden, positionIDs: prepared.positionIDs)
        return merge(hidden, tokens: tokens)
    }

    /// Patch embedding, interpolated positions, the class token and `ln_pre`.
    private func embeddings(
        pixelValues: [Float], gridHeight: Int, gridWidth: Int
    ) throws -> (hidden: [Float], positionIDs: [Int32]) {
        let tokens = gridHeight * gridWidth
        let block = config.blockPixels
        let patch = config.patchSize
        let merge = config.mergeSize
        let hidden = config.hiddenSize
        let nativeCount = tokens * merge * merge
        var native = [Float](repeating: 0, count: nativeCount * config.nativePatchElements)
        for token in 0..<tokens {
            for innerRow in 0..<merge {
                for innerColumn in 0..<merge {
                    let target =
                        (token * merge * merge + innerRow * merge + innerColumn)
                        * config.nativePatchElements
                    for row in 0..<patch {
                        for column in 0..<patch {
                            let source =
                                ((token * block + innerRow * patch + row) * block
                                    + innerColumn * patch + column) * 3
                            let destination = (row * patch + column) * 3
                            native[target + destination] = pixelValues[source]
                            native[target + destination + 1] = pixelValues[source + 1]
                            native[target + destination + 2] = pixelValues[source + 2]
                        }
                    }
                }
            }
        }
        var patches = VisionMath.linear(
            native, rows: nativeCount, columns: config.nativePatchElements,
            weight: patchWeight, out: hidden, bias: nil)
        let sampler = try VisionPositions.sampler(
            plane: VisionPositions.Plane(
                height: gridHeight * merge, width: gridWidth * merge, temporal: 1),
            side: config.positionGridSide, merge: merge, alignCorners: false)
        let position = positionEmbedding(
            tokens: nativeCount, indices: sampler.indices, weights: sampler.weights)
        for index in 0..<patches.count { patches[index] += position[index] }

        let sequence = nativeCount + 1
        var hiddenStates = [Float](repeating: 0, count: sequence * hidden)
        for dimension in 0..<hidden {
            hiddenStates[dimension] = classEmbedding[dimension] + classPosition[dimension]
        }
        for patchIndex in 0..<nativeCount {
            let source = patchIndex * hidden
            let target = (patchIndex + 1) * hidden
            for dimension in 0..<hidden {
                hiddenStates[target + dimension] = patches[source + dimension]
            }
        }
        hiddenStates = VisionMath.layerNorm(
            hiddenStates, rows: sequence, columns: hidden,
            weight: lnPreWeight, bias: lnPreBias, eps: config.layerNormEps)

        var positionIDs = [Int32](repeating: 0, count: sequence * 2)
        for patchIndex in 0..<nativeCount {
            positionIDs[(patchIndex + 1) * 2] = sampler.positionIDs[patchIndex * 2] + 1
            positionIDs[(patchIndex + 1) * 2 + 1] =
                sampler.positionIDs[patchIndex * 2 + 1] + 1
        }
        return (hiddenStates, positionIDs)
    }

    private func runLayers(
        _ input: [Float], positionIDs: [Int32]
    ) -> [Float] {
        let hidden = config.hiddenSize
        let sequence = input.count / hidden
        var hiddenStates = input
        for layer in layers {
            let normed = VisionMath.layerNorm(
                hiddenStates, rows: sequence, columns: hidden,
                weight: layer.ln1Weight, bias: layer.ln1Bias,
                eps: config.layerNormEps)
            var q = VisionMath.linear(
                normed, rows: sequence, columns: hidden,
                weight: layer.qWeight, out: hidden, bias: layer.qBias)
            var k = VisionMath.linear(
                normed, rows: sequence, columns: hidden,
                weight: layer.kWeight, out: hidden, bias: layer.kBias)
            let v = VisionMath.linear(
                normed, rows: sequence, columns: hidden,
                weight: layer.vWeight, out: hidden, bias: layer.vBias)
            applyRoPE(
                q: &q, k: &k, tokens: sequence, positionIDs: positionIDs)
            let attended = attention(q: q, k: k, v: v, tokens: sequence)
            let projected = VisionMath.linear(
                attended, rows: sequence, columns: hidden,
                weight: layer.oWeight, out: hidden, bias: layer.oBias)
            for index in 0..<hiddenStates.count {
                hiddenStates[index] += layer.scale1[index % hidden] * projected[index]
            }

            let normed2 = VisionMath.layerNorm(
                hiddenStates, rows: sequence, columns: hidden,
                weight: layer.ln2Weight, bias: layer.ln2Bias,
                eps: config.layerNormEps)
            let expanded = VisionMath.linear(
                normed2, rows: sequence, columns: hidden,
                weight: layer.fc1Weight, out: config.intermediateSize,
                bias: layer.fc1Bias)
            let activated = VisionMath.gelu(expanded)
            let contracted = VisionMath.linear(
                activated, rows: sequence, columns: config.intermediateSize,
                weight: layer.fc2Weight, out: hidden, bias: layer.fc2Bias)
            for index in 0..<hiddenStates.count {
                hiddenStates[index] += layer.scale2[index % hidden] * contracted[index]
            }
        }
        return hiddenStates
    }

    private func merge(_ hiddenStates: [Float], tokens: Int) -> [Float] {
        let merge = config.mergeSize
        let hidden = config.hiddenSize
        var merged = [Float](repeating: 0, count: tokens * config.mergedElements)
        for token in 0..<tokens {
            for inner in 0..<(merge * merge) {
                let source = (1 + token * merge * merge + inner) * hidden
                let target = token * config.mergedElements + inner * hidden
                for dimension in 0..<hidden {
                    merged[target + dimension] = hiddenStates[source + dimension]
                }
            }
        }
        let projected = VisionMath.linear(
            merged, rows: tokens, columns: config.mergedElements,
            weight: projInWeight, out: config.projectionHidden, bias: nil)
        let activated = VisionMath.gelu(projected)
        return VisionMath.linear(
            activated, rows: tokens, columns: config.projectionHidden,
            weight: projOutWeight, out: config.textHidden, bias: nil)
    }

    private func positionEmbedding(
        tokens: Int, indices: [Int32], weights: [Float]
    ) -> [Float] {
        let hidden = config.hiddenSize
        let taps = indices.count / tokens
        var result = [Float](repeating: 0, count: tokens * hidden)
        for token in 0..<tokens {
            for tap in 0..<taps {
                let row = Int(indices[token * taps + tap])
                let weight = weights[token * taps + tap]
                let source = row * hidden
                let target = token * hidden
                for dimension in 0..<hidden {
                    result[target + dimension] += positionWeight[source + dimension] * weight
                }
            }
        }
        return result
    }

    /// Axial RoPE: the 16 frequencies of each axis are interleaved and the
    /// width half precedes the height half, exactly as the reference's
    /// `recomposition_frequencies` builds the 64-wide cos/sin.
    private func applyRoPE(
        q: inout [Float], k: inout [Float], tokens: Int, positionIDs: [Int32]
    ) {
        let headDim = config.headDim
        let spatial = headDim / 2
        let frequencies = spatial / 2
        var inverse = [Float](repeating: 0, count: frequencies)
        for index in 0..<frequencies {
            inverse[index] = Float(
                1 / pow(config.ropeTheta, Double(index * 2) / Double(spatial)))
        }
        for token in 0..<tokens {
            let height = Float(positionIDs[token * 2])
            let width = Float(positionIDs[token * 2 + 1])
            var cosine = [Float](repeating: 0, count: headDim)
            var sine = [Float](repeating: 0, count: headDim)
            for index in 0..<frequencies {
                let wAngle = width * inverse[index]
                let hAngle = height * inverse[index]
                let wc = cos(wAngle), ws = sin(wAngle)
                let hc = cos(hAngle), hs = sin(hAngle)
                cosine[2 * index] = wc
                cosine[2 * index + 1] = wc
                cosine[spatial + 2 * index] = hc
                cosine[spatial + 2 * index + 1] = hc
                sine[2 * index] = ws
                sine[2 * index + 1] = ws
                sine[spatial + 2 * index] = hs
                sine[spatial + 2 * index + 1] = hs
            }
            for head in 0..<config.numHeads {
                let base = token * config.hiddenSize + head * headDim
                // Pairwise rotation `(x0, x1) -> (-x1, x0)`, not Qwen's
                // half-split: the frequencies are repeated on adjacent
                // channels, so the partner of dim 2i is 2i+1.
                for pair in 0..<(headDim / 2) {
                    let dimension = pair * 2
                    let even = base + dimension
                    let odd = even + 1
                    let q0 = q[even]
                    let q1 = q[odd]
                    q[even] = q0 * cosine[dimension] - q1 * sine[dimension]
                    q[odd] = q1 * cosine[dimension + 1] + q0 * sine[dimension + 1]
                    let k0 = k[even]
                    let k1 = k[odd]
                    k[even] = k0 * cosine[dimension] - k1 * sine[dimension]
                    k[odd] = k1 * cosine[dimension + 1] + k0 * sine[dimension + 1]
                }
            }
        }
    }

    private func attention(
        q: [Float], k: [Float], v: [Float], tokens: Int
    ) -> [Float] {
        let hidden = config.hiddenSize
        let headDim = config.headDim
        let scale = 1 / Float(headDim).squareRoot()
        var result = [Float](repeating: 0, count: tokens * hidden)
        for head in 0..<config.numHeads {
            var scores = [Float](repeating: 0, count: tokens * tokens)
            for row in 0..<tokens {
                for column in 0..<tokens {
                    var sum: Float = 0
                    for dimension in 0..<headDim {
                        sum +=
                            q[row * hidden + head * headDim + dimension]
                            * k[column * hidden + head * headDim + dimension]
                    }
                    scores[row * tokens + column] = sum * scale
                }
            }
            for row in 0..<tokens {
                VisionMath.softmaxInPlace(&scores, offset: row * tokens, count: tokens)
            }
            for row in 0..<tokens {
                for dimension in 0..<headDim {
                    var sum: Float = 0
                    for column in 0..<tokens {
                        sum +=
                            scores[row * tokens + column]
                            * v[column * hidden + head * headDim + dimension]
                    }
                    result[row * hidden + head * headDim + dimension] = sum
                }
            }
        }
        return result
    }
}

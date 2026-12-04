import Foundation

/// A configurable vision transformer: patch embedding, interpolated learned
/// position embedding, axial-2D-RoPE attention, MLP blocks and the 2×2 merger.
///
/// The first implementation runs on the CPU through Accelerate. It exists to
/// prove the port against the reference oracle; the same geometry serves the
/// 27×1152 and 23×1024 towers once their weights and preprocessing are wired
/// in.
package final class VisionTower {
    private struct Block {
        let norm1Weight: [Float]
        let norm1Bias: [Float]
        let norm2Weight: [Float]
        let norm2Bias: [Float]
        let qkvWeight: [Float]
        let qkvBias: [Float]
        let projWeight: [Float]
        let projBias: [Float]
        let fc1Weight: [Float]
        let fc1Bias: [Float]
        let fc2Weight: [Float]
        let fc2Bias: [Float]
    }

    package let config: VisionTowerConfig
    private let patchWeight: [Float]
    private let patchBias: [Float]
    private let positionWeight: [Float]
    private let mergerNormWeight: [Float]
    private let mergerNormBias: [Float]
    private let mergerFC1Weight: [Float]
    private let mergerFC1Bias: [Float]
    private let mergerFC2Weight: [Float]
    private let mergerFC2Bias: [Float]
    private let blocks: [Block]

    package init(config: VisionTowerConfig, store: VisionWeightStore) throws {
        self.config = config
        self.patchWeight = try store.float(named: "patch_embed.proj.weight")
        self.patchBias = try store.float(named: "patch_embed.proj.bias")
        self.positionWeight = try store.float(named: "pos_embed.weight")
        self.mergerNormWeight = try store.float(named: "merger.norm.weight")
        self.mergerNormBias = try store.float(named: "merger.norm.bias")
        self.mergerFC1Weight = try store.float(named: "merger.linear_fc1.weight")
        self.mergerFC1Bias = try store.float(named: "merger.linear_fc1.bias")
        self.mergerFC2Weight = try store.float(named: "merger.linear_fc2.weight")
        self.mergerFC2Bias = try store.float(named: "merger.linear_fc2.bias")
        var loaded: [Block] = []
        loaded.reserveCapacity(config.depth)
        for layer in 0..<config.depth {
            func weight(_ suffix: String) throws -> [Float] {
                try store.float(named: "blocks.\(layer).\(suffix)")
            }
            loaded.append(
                Block(
                    norm1Weight: try weight("norm1.weight"),
                    norm1Bias: try weight("norm1.bias"),
                    norm2Weight: try weight("norm2.weight"),
                    norm2Bias: try weight("norm2.bias"),
                    qkvWeight: try weight("attn.qkv.weight"),
                    qkvBias: try weight("attn.qkv.bias"),
                    projWeight: try weight("attn.proj.weight"),
                    projBias: try weight("attn.proj.bias"),
                    fc1Weight: try weight("mlp.linear_fc1.weight"),
                    fc1Bias: try weight("mlp.linear_fc1.bias"),
                    fc2Weight: try weight("mlp.linear_fc2.weight"),
                    fc2Bias: try weight("mlp.linear_fc2.bias")))
        }
        self.blocks = loaded
    }

    /// `patches` is [tokens, patchElements] row-major; `positionIndices` and
    /// `positionWeights` are [tokens, mergeUnit] bilinear samples into the
    /// learned position grid; `positionIDs` is [tokens, 2] (h, w).
    package func forward(
        patches: [Float], tokens: Int,
        positionIndices: [Int32], positionWeights: [Float],
        positionIDs: [Int32], segmentLengths: [Int]? = nil
    ) throws -> [Float] {
        guard patches.count == tokens * config.patchElements,
            positionIndices.count == tokens * config.mergeUnit,
            positionWeights.count == tokens * config.mergeUnit,
            positionIDs.count == tokens * 2,
            tokens % config.mergeUnit == 0
        else {
            throw VisionTowerError.badGeometry("input shapes do not match the tower")
        }
        if let segmentLengths {
            guard segmentLengths.allSatisfy({ $0 > 0 }),
                segmentLengths.reduce(0, +) == tokens
            else {
                throw VisionTowerError.badGeometry(
                    "attention segments do not cover the token sequence")
            }
        }
        var hidden = VisionMath.linear(
            patches, rows: tokens, columns: config.patchElements,
            weight: patchWeight, out: config.hiddenSize, bias: patchBias)
        let position = positionEmbedding(
            tokens: tokens, indices: positionIndices, weights: positionWeights)
        for index in 0..<hidden.count {
            hidden[index] += position[index]
        }

        for block in blocks {
            let normed = VisionMath.layerNorm(
                hidden, rows: tokens, columns: config.hiddenSize,
                weight: block.norm1Weight, bias: block.norm1Bias,
                eps: config.layerNormEps)
            let qkv = VisionMath.linear(
                normed, rows: tokens, columns: config.hiddenSize,
                weight: block.qkvWeight, out: config.hiddenSize * 3,
                bias: block.qkvBias)
            let attention = attention(
                qkv, tokens: tokens, positionIDs: positionIDs,
                segmentLengths: segmentLengths)
            let projected = VisionMath.linear(
                attention, rows: tokens, columns: config.hiddenSize,
                weight: block.projWeight, out: config.hiddenSize, bias: block.projBias)
            for index in 0..<hidden.count { hidden[index] += projected[index] }

            let normed2 = VisionMath.layerNorm(
                hidden, rows: tokens, columns: config.hiddenSize,
                weight: block.norm2Weight, bias: block.norm2Bias,
                eps: config.layerNormEps)
            let expanded = VisionMath.linear(
                normed2, rows: tokens, columns: config.hiddenSize,
                weight: block.fc1Weight, out: config.intermediateSize,
                bias: block.fc1Bias)
            let activated = VisionMath.geluTanh(expanded)
            let contracted = VisionMath.linear(
                activated, rows: tokens, columns: config.intermediateSize,
                weight: block.fc2Weight, out: config.hiddenSize,
                bias: block.fc2Bias)
            for index in 0..<hidden.count { hidden[index] += contracted[index] }
        }

        let normalized = VisionMath.layerNorm(
            hidden, rows: tokens, columns: config.hiddenSize,
            weight: mergerNormWeight, bias: mergerNormBias,
            eps: config.layerNormEps)
        var merged = [Float](repeating: 0, count: (tokens / config.mergeUnit) * config.mergedHidden)
        for row in 0..<(tokens / config.mergeUnit) {
            let source = row * config.mergedHidden
            for index in 0..<config.mergedHidden {
                merged[source + index] = normalized[source + index]
            }
        }
        let mergedFC1 = VisionMath.linear(
            merged, rows: tokens / config.mergeUnit, columns: config.mergedHidden,
            weight: mergerFC1Weight, out: config.mergedHidden, bias: mergerFC1Bias)
        let mergedActivated = VisionMath.geluTanh(mergedFC1)
        return VisionMath.linear(
            mergedActivated, rows: tokens / config.mergeUnit,
            columns: config.mergedHidden, weight: mergerFC2Weight,
            out: config.outHiddenSize, bias: mergerFC2Bias)
    }

    private func positionEmbedding(
        tokens: Int, indices: [Int32], weights: [Float]
    ) -> [Float] {
        var result = [Float](repeating: 0, count: tokens * config.hiddenSize)
        for token in 0..<tokens {
            for corner in 0..<config.mergeUnit {
                let row = Int(indices[token * config.mergeUnit + corner])
                let weight = weights[token * config.mergeUnit + corner]
                let source = row * config.hiddenSize
                let target = token * config.hiddenSize
                for index in 0..<config.hiddenSize {
                    result[target + index] += positionWeight[source + index] * weight
                }
            }
        }
        return result
    }

    private func attention(
        _ qkv: [Float], tokens: Int, positionIDs: [Int32],
        segmentLengths: [Int]?
    ) -> [Float] {
        let hidden = config.hiddenSize
        let headDim = config.headDim
        let scale = 1 / Float(headDim).squareRoot()
        var result = [Float](repeating: 0, count: tokens * hidden)
        for head in 0..<config.numHeads {
            var q = [Float](repeating: 0, count: tokens * headDim)
            var k = [Float](repeating: 0, count: tokens * headDim)
            var v = [Float](repeating: 0, count: tokens * headDim)
            for token in 0..<tokens {
                let base = token * hidden * 3 + head * headDim
                let target = token * headDim
                for dim in 0..<headDim {
                    q[target + dim] = qkv[base + dim]
                    k[target + dim] = qkv[base + hidden + dim]
                    v[target + dim] = qkv[base + hidden * 2 + dim]
                }
            }
            VisionMath.applyAxialRoPE(
                q: &q, k: &k, tokens: tokens, headDim: headDim,
                positionIDs: positionIDs, theta: config.ropeTheta)
            // Video attention is per frame (`cu_seqlens` splits the packed
            // sequence); an image is one segment.
            var start = 0
            for length in segmentLengths ?? [tokens] {
                let end = start + length
                var scores = [Float](repeating: 0, count: length * length)
                for row in start..<end {
                    let rowBase = (row - start) * length
                    for column in start..<end {
                        var sum: Float = 0
                        for dim in 0..<headDim {
                            sum += q[row * headDim + dim] * k[column * headDim + dim]
                        }
                        scores[rowBase + column - start] = sum * scale
                    }
                    VisionMath.softmaxInPlace(&scores, offset: rowBase, count: length)
                }
                for row in start..<end {
                    let rowBase = (row - start) * length
                    for dim in 0..<headDim {
                        var sum: Float = 0
                        for column in start..<end {
                            sum +=
                                scores[rowBase + column - start]
                                * v[column * headDim + dim]
                        }
                        result[row * hidden + head * headDim + dim] = sum
                    }
                }
                start = end
            }
        }
        return result
    }
}

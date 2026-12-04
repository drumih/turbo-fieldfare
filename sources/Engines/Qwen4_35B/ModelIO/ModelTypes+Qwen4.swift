import Foundation
import TinyTitanCore

/// Qwen 4 Flash-lineage runtime presets.
///
/// Split from `ModelTypes.swift` under the 500-line-per-file rule. The presets
/// are a separate family from `qwen38FlashNext` on purpose: the 4.0 lineage
/// can change a field without touching the 3.8 model, and the loader/cross-check
/// pair on the repack side is separate for the same reason.
extension ArchConfig {

    /// Qwen 4 35B-A3B (`Qwen/Qwen4-35B-A3B`, pinned sha `c06f0c19`), text-only.
    ///
    /// Reconciled with the published checkpoint's `config.json` (TT-149): this
    /// is the first Flash-lineage release, so the preset is its geometry. The
    /// 120B contract the preset once held (the `qwen4_omni_moe` shape) is a
    /// different width under the same family; `ArchConfig.resolved` reads the
    /// manifest whenever an install's geometry differs from the preset, so a
    /// wider Flash install still loads at its own declared shape. The repack
    /// side's matching contracts are `crossCheckQwen4Flash` (120B) and
    /// `crossCheckProductionQwen4Flash35B` (this one).
    public static let qwen4Flash = ArchConfig(
        hiddenSize: 2048,
        intermediateSize: 512,
        moeIntermediateSize: 512,
        numHeads: 16,
        numKVHeads: 2,
        numFullKVHeads: 2,
        headDim: 256,
        fullHeadDim: 256,
        vocabSize: 248_320,
        slidingWindow: 0,
        finalLogitSoftcap: 0.0,
        ropeTheta: 10_000_000.0,
        fullRopeTheta: 10_000_000.0,
        partialRotaryFactor: 0.25,
        numLayers: 40,
        numExperts: 256,
        topKExperts: 8,
        tieWordEmbeddings: false,
        attentionKEqV: false,
        fullAttentionLayerMask: Self.qwen4LayerMask(),
        hiddenActivation: "silu",
        family: "qwen4flash",
        attnOutputGate: true,
        attentionScale: 0.0625,  // 256^-0.5
        embeddingScaledBySqrtHidden: false,
        routerScaled: false,
        ffnSandwichNorms: false,
        sharedExpertGated: true,
        ropeNeoxSubdim: true,
        linearAttention: LinearAttentionConfig(
            numKHeads: 16, numVHeads: 32,
            keyHeadDim: 128, valueHeadDim: 128,
            convKernelSize: 4,
            outputGate: .sigmoid),
        hyperConnections: HyperConnectionConfig(count: 4, lowRank: 256),
        sparseIndexer: SparseIndexerConfig(
            numHeads: 4, numKVHeads: 1, headDim: 128,
            budget: 2048, compressRatio: 4),
        ple: PLEConfig(
            layerIndices: [1],  // config ple_layer_ids [2] is 1-based
            embedDim: 2048,
            convKernelSize: 4,
            ngramSize: 3,
            vocabSizeBase: 10_000_000,
            headsPerNgram: 8,
            vocabDivisor: 512,
            seed: 1234),
        routerNormTopK: true,
        quantGroupSize: 64)

    /// The Qwen 4 35B-A3B draft. One full-attention layer, no DeltaNet, no
    /// n-gram block; everything else is the target's geometry because the
    /// draft has to speak the same residual.
    public static let qwen4FlashMTP = ArchConfig(
        hiddenSize: 2048,
        intermediateSize: 512,
        moeIntermediateSize: 512,
        numHeads: 16,
        numKVHeads: 2,
        numFullKVHeads: 2,
        headDim: 256,
        fullHeadDim: 256,
        vocabSize: 248_320,
        slidingWindow: 0,
        finalLogitSoftcap: 0.0,
        ropeTheta: 10_000_000.0,
        fullRopeTheta: 10_000_000.0,
        partialRotaryFactor: 0.25,
        numLayers: 1,
        numExperts: 256,
        topKExperts: 8,
        tieWordEmbeddings: false,
        attentionKEqV: false,
        fullAttentionLayerMask: [1],
        hiddenActivation: "silu",
        family: "qwen4flash_mtp",
        attnOutputGate: true,
        attentionScale: 0.0625,
        embeddingScaledBySqrtHidden: false,
        routerScaled: false,
        ffnSandwichNorms: false,
        sharedExpertGated: true,
        ropeNeoxSubdim: true,
        linearAttention: .none,
        hyperConnections: HyperConnectionConfig(count: 4, lowRank: 256),
        sparseIndexer: SparseIndexerConfig(
            numHeads: 4, numKVHeads: 1, headDim: 128,
            budget: 2048, compressRatio: 4),
        ple: .none,
        routerNormTopK: true,
        quantGroupSize: 64)

    private static func qwen4LayerMask() -> [UInt8] {
        // The published checkpoint's layer_types: 30 gated-DeltaNet layers and
        // 10 full-attention (QSA) layers on the every-4th cadence. Kept as its
        // own function so a later Flash checkpoint with a different pattern
        // changes only this family's mask.
        var mask = [UInt8](repeating: 2, count: 40)
        for i in stride(from: 3, to: 40, by: 4) { mask[i] = 1 }
        return mask
    }
}

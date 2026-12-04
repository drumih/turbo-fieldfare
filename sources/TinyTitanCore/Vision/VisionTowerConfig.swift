import Foundation

/// Geometry of one vision tower. The shipped 27-block tower is 1152-wide with
/// 16 heads; the 23-block tower is 1024-wide. The forward is generic over these
/// fields.
package struct VisionTowerConfig: Sendable, Equatable, Hashable {
    package let depth: Int
    package let hiddenSize: Int
    package let numHeads: Int
    package let intermediateSize: Int
    package let inChannels: Int
    package let patchSize: Int
    package let temporalPatchSize: Int
    package let spatialMergeSize: Int
    package let positionEmbeddings: Int
    package let outHiddenSize: Int
    package let ropeTheta: Double
    package let layerNormEps: Float
    /// `interpolation_align_corners` from the checkpoint's vision config. The
    /// reference sampler defaults to false; the shipped 27-block tower sets it
    /// true, so the value travels with the geometry rather than being assumed
    /// at the call site.
    package let positionAlignCorners: Bool

    package init(
        depth: Int, hiddenSize: Int, numHeads: Int, intermediateSize: Int,
        inChannels: Int = 3, patchSize: Int, temporalPatchSize: Int = 2,
        spatialMergeSize: Int = 2, positionEmbeddings: Int,
        outHiddenSize: Int, ropeTheta: Double = 10_000,
        layerNormEps: Float = 1e-6, positionAlignCorners: Bool = true
    ) {
        self.depth = depth
        self.hiddenSize = hiddenSize
        self.numHeads = numHeads
        self.intermediateSize = intermediateSize
        self.inChannels = inChannels
        self.patchSize = patchSize
        self.temporalPatchSize = temporalPatchSize
        self.spatialMergeSize = spatialMergeSize
        self.positionEmbeddings = positionEmbeddings
        self.outHiddenSize = outHiddenSize
        self.ropeTheta = ropeTheta
        self.layerNormEps = layerNormEps
        self.positionAlignCorners = positionAlignCorners
    }

    package var headDim: Int { hiddenSize / numHeads }
    package var mergeUnit: Int { spatialMergeSize * spatialMergeSize }
    package var mergedHidden: Int { hiddenSize * mergeUnit }
    package var patchElements: Int {
        inChannels * temporalPatchSize * patchSize * patchSize
    }
    package var positionGridSide: Int {
        Int(Double(positionEmbeddings).squareRoot().rounded())
    }

    /// Stable identity for the encoder's per-sidecar cache.
    package var cacheKey: String {
        [
            depth, hiddenSize, numHeads, intermediateSize, inChannels,
            patchSize, temporalPatchSize, spatialMergeSize, positionEmbeddings,
            outHiddenSize,
        ].map(String.init).joined(separator: ",")
            + ",\(ropeTheta),\(layerNormEps),\(positionAlignCorners)"
    }
}

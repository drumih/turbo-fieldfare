import Foundation

/// Geometry of the class-token vision transformer: a linear patch embedding,
/// a learned position table interpolated to the patch grid, one class token per
/// image, layer-scale pre-norm blocks and a two-layer merger.
///
/// This is a different architecture from the Qwen2-VL-lineage tower in
/// `VisionTower`, not a configuration of it: the class token, exact GELU,
/// layer-scale gammas and the 4096→2304 projector all change the graph.
package struct ClassTokenVisionConfig: Sendable, Equatable, Hashable {
    package let depth: Int
    package let hiddenSize: Int
    package let numHeads: Int
    package let intermediateSize: Int
    package let patchSize: Int
    package let mergeSize: Int
    package let positionGridSide: Int
    package let projectionHidden: Int
    package let textHidden: Int
    package let layerNormEps: Float
    package let ropeTheta: Double

    package init(
        depth: Int, hiddenSize: Int, numHeads: Int, intermediateSize: Int,
        patchSize: Int, mergeSize: Int, positionGridSide: Int,
        projectionHidden: Int, textHidden: Int,
        layerNormEps: Float = 1e-5, ropeTheta: Double = 10_000
    ) {
        self.depth = depth
        self.hiddenSize = hiddenSize
        self.numHeads = numHeads
        self.intermediateSize = intermediateSize
        self.patchSize = patchSize
        self.mergeSize = mergeSize
        self.positionGridSide = positionGridSide
        self.projectionHidden = projectionHidden
        self.textHidden = textHidden
        self.layerNormEps = layerNormEps
        self.ropeTheta = ropeTheta
    }

    package var headDim: Int { hiddenSize / numHeads }
    package var blockPixels: Int { patchSize * mergeSize }
    package var nativePatchElements: Int { 3 * patchSize * patchSize }
    package var mergedElements: Int { mergeSize * mergeSize * hiddenSize }

    package var cacheKey: String {
        [
            depth, hiddenSize, numHeads, intermediateSize, patchSize, mergeSize,
            positionGridSide, projectionHidden, textHidden,
        ].map(String.init).joined(separator: ",") + ",\(layerNormEps),\(ropeTheta)"
    }
}

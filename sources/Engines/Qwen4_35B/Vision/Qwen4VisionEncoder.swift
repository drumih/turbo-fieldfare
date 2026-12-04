import Foundation
import TinyTitanCore

/// The Qwen 4 tower's geometry and install layout. The forward itself is the
/// shared `VisionEncoder`, so the identical 27-block tower in the Ornith
/// plugin can reuse it without importing this target.
package enum Qwen4VisionEncoder {
    /// 27 blocks of 1152, 16 heads, patch 16, temporal 2, merge 2, learned
    /// 48×48 positions, 4608 → 2048 merger.
    package static let config = VisionTowerConfig(
        depth: 27, hiddenSize: 1_152, numHeads: 16, intermediateSize: 4_304,
        patchSize: 16, temporalPatchSize: 2, spatialMergeSize: 2,
        positionEmbeddings: 2_304, outHiddenSize: 2_048, ropeTheta: 10_000,
        layerNormEps: 1e-6, positionAlignCorners: true)

    package static let sidecarRelativePath = "vision/vision_weights.safetensors"

    package static func sidecar(in install: URL) -> URL {
        install.appendingPathComponent(sidecarRelativePath)
    }

    package static func isAvailable(in install: URL) -> Bool {
        VisionEncoder.isAvailable(sidecar: sidecar(in: install))
    }

    package static func encode(image data: Data, install: URL) throws -> EncodedMedia {
        try encode(image: data, weights: sidecar(in: install))
    }

    package static func encode(image data: Data, weights: URL) throws -> EncodedMedia {
        try VisionEncoder.encode(image: data, sidecar: weights, config: config)
    }
}

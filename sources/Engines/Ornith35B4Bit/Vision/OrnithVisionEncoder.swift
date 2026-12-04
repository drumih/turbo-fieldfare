import Foundation
import TinyTitanCore

/// Ornith 1.5 35B-A3B shares Qwen 4's 27-block, 1152-wide ViT tensor for
/// tensor; only the owner differs. The geometry and sidecar layout live here so
/// the plugin can expose the shared `VisionEncoder` without importing another
/// engine target.
package enum OrnithVisionEncoder {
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
        try VisionEncoder.encode(
            image: data, sidecar: sidecar(in: install), config: config)
    }
}

import Foundation
import TinyTitanCore

/// The NVFP4 install's copy of the class-token ViT geometry. The two Inkling
/// plugins are separate targets that may not import each other, so the small
/// config is repeated; the forward is the shared Core encoder.
package enum Inkling2VisionEncoder {
    package static let config = ClassTokenVisionConfig(
        depth: 23, hiddenSize: 1_024, numHeads: 16, intermediateSize: 4_096,
        patchSize: 20, mergeSize: 2, positionGridSide: 32,
        projectionHidden: 4_096, textHidden: 2_304,
        layerNormEps: 1e-5, ropeTheta: 10_000)

    package static let sidecarRelativePath = "vision/vision_weights.safetensors"

    package static func sidecar(in install: URL) -> URL {
        install.appendingPathComponent(sidecarRelativePath)
    }

    package static func isAvailable(in install: URL) -> Bool {
        ClassTokenVisionEncoder.isAvailable(sidecar: sidecar(in: install))
    }

    package static func encode(image data: Data, install: URL) throws -> EncodedMedia {
        try ClassTokenVisionEncoder.encode(
            image: data, sidecar: sidecar(in: install), config: config)
    }
}

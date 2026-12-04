import Foundation
import TinyTitanCore

/// Ornith's video path: the same 27-block tower as its image path, fed from the
/// AVFoundation sampler.
package enum OrnithVideoEncoder {
    package static func encode(
        video data: Data, install: URL
    ) async throws -> EncodedVideo {
        let sampled = try await VideoFrameSampler.sample(video: data)
        return try VisionEncoder.encodeVideo(
            frames: sampled.frames, timestamps: sampled.times,
            sidecar: OrnithVisionEncoder.sidecar(in: install),
            config: OrnithVisionEncoder.config)
    }
}

import Foundation
import TinyTitanCore

/// Samples a video and runs the shared video encoder. The tower geometry and
/// sidecar are the image encoder's; only the frame source differs.
package enum Qwen4VideoEncoder {
    package static func encode(
        video data: Data, install: URL
    ) async throws -> EncodedVideo {
        let sampled = try await VideoFrameSampler.sample(video: data)
        return try VisionEncoder.encodeVideo(
            frames: sampled.frames, timestamps: sampled.times,
            sidecar: Qwen4VisionEncoder.sidecar(in: install),
            config: Qwen4VisionEncoder.config)
    }
}

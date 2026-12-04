import Foundation
import Testing
import TinyTitanCore
@testable import Qwen4_35B

/// Model-gated end-to-end of the video path (AVFoundation sampling → temporal
/// packing → per-frame attention):
///
///     TINYTITAN_VISION_WEIGHTS=models/qwen4-35b-a3b_4E16R/vision/vision_weights.safetensors \
///     TINYTITAN_VIDEO_SAMPLE=.build/qwen4-video-oracle/red.mp4 \
///       swift test --no-parallel --filter QwenVideoEncoderTests
@Suite("Qwen video encoder")
struct QwenVideoEncoderTests {
    private static var enabled: Bool {
        let environment = ProcessInfo.processInfo.environment
        return environment["TINYTITAN_VISION_WEIGHTS"] != nil
            && environment["TINYTITAN_VIDEO_SAMPLE"] != nil
    }

    @Test(.enabled(if: enabled))
    func theRedClipBecomesTwoTemporalGroups() async throws {
        let environment = ProcessInfo.processInfo.environment
        let weights = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_VISION_WEIGHTS"]))
        let sample = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_VIDEO_SAMPLE"]))
        let install = weights.deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: sample)
        let encoded = try await Qwen4VideoEncoder.encode(
            video: data, install: install)
        #expect(encoded.groupCount == 2)
        #expect(encoded.frameTokenCount > 0)
        #expect(encoded.hiddenSize == 2_048)
        #expect(encoded.timestamps.count == encoded.groupCount)
        #expect(
            encoded.rows.count
                == encoded.groupCount * encoded.frameTokenCount * encoded.hiddenSize)
        #expect(encoded.timestamps[0] <= encoded.timestamps[1])
        print(
            "video encoder: groups=\(encoded.groupCount) tokens/group=\(encoded.frameTokenCount) times=\(encoded.timestamps)"
        )
    }
}

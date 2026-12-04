import Foundation
import Testing
import TinyTitanCore
@testable import Qwen4_35B

/// Model-gated check that the plugin's encoder turns a real 300×200 PNG into
/// the reference tower's projected rows:
///
///     TINYTITAN_VISION_WEIGHTS=models/qwen4-35b-a3b_4E16R/vision/vision_weights.safetensors \
///     TINYTITAN_VISION_ORACLE=.build/qwen4-vision-oracle \
///       swift test --no-parallel --filter Qwen4VisionEncoderTests
@Suite("Qwen 4 vision encoder")
struct Qwen4VisionEncoderTests {
    private static var enabled: Bool {
        let environment = ProcessInfo.processInfo.environment
        return environment["TINYTITAN_VISION_WEIGHTS"] != nil
            && environment["TINYTITAN_VISION_ORACLE"] != nil
    }

    @Test(.enabled(if: enabled))
    func theEncodedImageMatchesTheReferencePooler() throws {
        let environment = ProcessInfo.processInfo.environment
        let weights = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_VISION_WEIGHTS"]))
        let oracle = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_VISION_ORACLE"]))
        let image = try Data(
            contentsOf: oracle.appendingPathComponent("image300x200.png"))
        let encoded = try Qwen4VisionEncoder.encode(image: image, weights: weights)
        let tokens = 70  // grid 14×20, merge 2
        let expected = try Self.readFloats(
            oracle.appendingPathComponent("pooler_300x200.f32"),
            count: tokens * Qwen4VisionEncoder.config.outHiddenSize)
        #expect(encoded.tokenCount == tokens)
        #expect(encoded.hiddenSize == Qwen4VisionEncoder.config.outHiddenSize)
        #expect(encoded.rows.count == expected.count)
        var maximum: Float = 0
        var total: Float = 0
        for index in 0..<expected.count {
            let delta = abs(encoded.rows[index] - expected[index])
            maximum = max(maximum, delta)
            total += delta
        }
        let mean = total / Float(expected.count)
        print("vision encoder: max |diff| \(maximum), mean |diff| \(mean)")
        #expect(mean < 0.01, "mean absolute difference \(mean)")
        #expect(maximum < 0.5, "maximum absolute difference \(maximum)")
    }

    /// The chat render emits the marker text; the tokenizer must turn it into
    /// the three control ids, not bytes, or the pad expansion has nothing to
    /// find.
    @Test(.enabled(if: enabled))
    func theVisionMarkersTokenizeAsThreeSpecialTokens() async throws {
        let environment = ProcessInfo.processInfo.environment
        let weights = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_VISION_WEIGHTS"]))
        let install = weights.deletingLastPathComponent().deletingLastPathComponent()
        let tokenizer = try await GFTokenizer.load(forModelDirectory: install)
        let markers = "<|vision_start|><|image_pad|><|vision_end|>"
        let ids = tokenizer.encode(markers, addBOS: false)
        #expect(ids.count == 3)
        #expect(tokenizer.decode(ids, skipSpecialTokens: false) == markers)
    }

    private static func readFloats(_ url: URL, count: Int) throws -> [Float] {
        let data = try Data(contentsOf: url)
        try #require(data.count == count * MemoryLayout<Float>.size)
        return data.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: Float.self))
        }
    }
}

import Foundation
import Testing
@testable import TinyTitanCore

/// Model-gated oracle for the Ornith 1.5 vision sidecar:
///
///     TINYTITAN_ORNITH_VISION_WEIGHTS=models/.vision/ornith-1.5-35b-a3b/vision_weights.safetensors \
///     TINYTITAN_ORNITH_VISION_ORACLE=.build/ornith-vision-oracle \
///       swift test --no-parallel --filter OrnithVisionOracleTests
@Suite("Ornith vision oracle")
struct OrnithVisionOracleTests {
    private static var enabled: Bool {
        let environment = ProcessInfo.processInfo.environment
        return environment["TINYTITAN_ORNITH_VISION_WEIGHTS"] != nil
            && environment["TINYTITAN_ORNITH_VISION_ORACLE"] != nil
    }

    private static let config = VisionTowerConfig(
        depth: 27, hiddenSize: 1_152, numHeads: 16, intermediateSize: 4_304,
        patchSize: 16, temporalPatchSize: 2, spatialMergeSize: 2,
        positionEmbeddings: 2_304, outHiddenSize: 2_048, ropeTheta: 10_000,
        layerNormEps: 1e-6, positionAlignCorners: true)

    @Test(.enabled(if: enabled))
    func theOrnithSidecarMatchesItsReferencePooler() throws {
        let environment = ProcessInfo.processInfo.environment
        let weights = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_ORNITH_VISION_WEIGHTS"]))
        let oracle = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_ORNITH_VISION_ORACLE"]))
        let image = try Data(
            contentsOf: oracle.appendingPathComponent("image300x200.png"))
        let encoded = try VisionEncoder.encode(
            image: image, sidecar: weights, config: Self.config)
        let expected = try Self.readFloats(
            oracle.appendingPathComponent("pooler.f32"),
            count: 70 * Self.config.outHiddenSize)
        #expect(encoded.tokenCount == 70)
        #expect(encoded.rows.count == expected.count)
        var maximum: Float = 0
        var total: Float = 0
        for index in 0..<expected.count {
            let delta = abs(encoded.rows[index] - expected[index])
            maximum = max(maximum, delta)
            total += delta
        }
        let mean = total / Float(expected.count)
        print("ornith vision: max |diff| \(maximum), mean |diff| \(mean)")
        #expect(mean < 0.01, "mean absolute difference \(mean)")
        #expect(maximum < 0.5, "maximum absolute difference \(maximum)")
    }

    private static func readFloats(_ url: URL, count: Int) throws -> [Float] {
        let data = try Data(contentsOf: url)
        try #require(data.count == count * MemoryLayout<Float>.size)
        return data.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: Float.self))
        }
    }
}

import Foundation
import Testing
@testable import TinyTitanCore

/// Model-gated video oracle: a 4-frame 160×96 clip, packed into a 2×10×16
/// patch grid, against `Qwen3VLVideoProcessor` and the reference tower.
///
///     TINYTITAN_VISION_WEIGHTS=models/qwen4-35b-a3b_4E16R/vision/vision_weights.safetensors \
///     TINYTITAN_VIDEO_ORACLE=.build/qwen4-video-oracle \
///       swift test --no-parallel --filter QwenVideoOracleTests
@Suite("Qwen video oracle")
struct QwenVideoOracleTests {
    private static var enabled: Bool {
        let environment = ProcessInfo.processInfo.environment
        return environment["TINYTITAN_VISION_WEIGHTS"] != nil
            && environment["TINYTITAN_VIDEO_ORACLE"] != nil
    }

    private static let config = VisionTowerConfig(
        depth: 27, hiddenSize: 1_152, numHeads: 16, intermediateSize: 4_304,
        patchSize: 16, temporalPatchSize: 2, spatialMergeSize: 2,
        positionEmbeddings: 2_304, outHiddenSize: 2_048, ropeTheta: 10_000,
        layerNormEps: 1e-6, positionAlignCorners: true)

    @Test(.enabled(if: enabled))
    func theVideoPreprocessorMatchesTheReference() throws {
        let environment = ProcessInfo.processInfo.environment
        let oracle = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_VIDEO_ORACLE"]))
        var frames: [VisionImage.RGB] = []
        for index in 0..<4 {
            let data = try Data(
                contentsOf: oracle.appendingPathComponent("frame\(index).png"))
            frames.append(try VisionImage.decode(data))
        }
        let output = try VideoPreprocessor.patches(frames: frames, config: Self.config)
        #expect(output.gridT == 2)
        #expect(output.gridH == 10)
        #expect(output.gridW == 16)
        let expected = try Self.readFloats(
            oracle.appendingPathComponent("patches.f32"),
            count: 320 * 1536)
        #expect(output.patches.count == expected.count)
        var maximum: Float = 0
        var total: Float = 0
        for index in 0..<expected.count {
            let delta = abs(output.patches[index] - expected[index])
            maximum = max(maximum, delta)
            total += delta
        }
        let mean = total / Float(expected.count)
        print("video preprocessing: max |diff| \(maximum), mean \(mean)")
        // The reference uses torchvision's uint8 resize; this is PIL's cubic.
        #expect(maximum < 0.02, "max pixel difference \(maximum)")
    }

    @Test(.enabled(if: enabled))
    func theTowerConsumesTheTemporalGrid() throws {
        let environment = ProcessInfo.processInfo.environment
        let weights = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_VISION_WEIGHTS"]))
        let oracle = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_VIDEO_ORACLE"]))
        var frames: [VisionImage.RGB] = []
        for index in 0..<4 {
            let data = try Data(
                contentsOf: oracle.appendingPathComponent("frame\(index).png"))
            frames.append(try VisionImage.decode(data))
        }
        let output = try VideoPreprocessor.patches(frames: frames, config: Self.config)
        let sampler = try VisionPositions.sampler(
            plane: VisionPositions.Plane(
                height: output.gridH, width: output.gridW, temporal: output.gridT),
            side: Self.config.positionGridSide, merge: Self.config.spatialMergeSize,
            alignCorners: Self.config.positionAlignCorners)
        let store = try VisionWeightStore(path: weights)
        let tower = try VisionTower(config: Self.config, store: store)
        let rows = try tower.forward(
            patches: output.patches, tokens: output.patches.count / Self.config.patchElements,
            positionIndices: sampler.indices, positionWeights: sampler.weights,
            positionIDs: sampler.positionIDs,
            segmentLengths: Array(
                repeating: output.gridH * output.gridW, count: output.gridT))
        let expected = try Self.readFloats(
            oracle.appendingPathComponent("pooler.f32"),
            count: 80 * Self.config.outHiddenSize)
        #expect(rows.count == expected.count)
        var maximum: Float = 0
        var total: Float = 0
        for index in 0..<expected.count {
            let delta = abs(rows[index] - expected[index])
            maximum = max(maximum, delta)
            total += delta
        }
        let mean = total / Float(expected.count)
        print("video tower: max |diff| \(maximum), mean |diff| \(mean)")
        #expect(mean < 0.02, "mean absolute difference \(mean)")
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

import Foundation
import Testing
@testable import TinyTitanCore

/// Model-gated oracle check for the native vision tower. Run it with:
///
///     TINYTITAN_VISION_WEIGHTS=models/qwen4-35b-a3b_4E16R/vision/vision_weights.safetensors \
///     TINYTITAN_VISION_ORACLE=.build/qwen4-vision-oracle \
///       swift test --no-parallel --filter Qwen4VisionTowerOracle
///
/// The oracle is the Qwen4MoeVisionModel reference output for the same 16×16
/// patch input; its tensors are produced by tools/export_vision_oracle (the
/// reference is Transformers 5.26, weights loaded with zero mismatches).
@Suite("Qwen 4 vision tower oracle")
struct Qwen4VisionTowerOracleTests {
    private static var enabled: Bool {
        let environment = ProcessInfo.processInfo.environment
        return environment["TINYTITAN_VISION_WEIGHTS"] != nil
            && environment["TINYTITAN_VISION_ORACLE"] != nil
    }

    @Test(.enabled(if: enabled))
    func theNativeTowerReproducesTheReferencePooler() throws {
        let environment = ProcessInfo.processInfo.environment
        let weights = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_VISION_WEIGHTS"]))
        let oracle = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_VISION_ORACLE"]))
        let tokens = 256
        let config = VisionTowerConfig(
            depth: 27, hiddenSize: 1152, numHeads: 16, intermediateSize: 4304,
            patchSize: 16, temporalPatchSize: 2, spatialMergeSize: 2,
            positionEmbeddings: 2304, outHiddenSize: 2048, ropeTheta: 10_000,
            layerNormEps: 1e-6)
        let patches = try Self.readFloats(
            oracle.appendingPathComponent("patches.f32"),
            count: tokens * config.patchElements)
        let indices = try Self.readInts(
            oracle.appendingPathComponent("pos_indices.i32"),
            count: tokens * config.mergeUnit)
        let positionWeights = try Self.readFloats(
            oracle.appendingPathComponent("pos_weights.f32"),
            count: tokens * config.mergeUnit)
        let positionIDs = try Self.readInts(
            oracle.appendingPathComponent("position_ids.i32"), count: tokens * 2)
        let expected = try Self.readFloats(
            oracle.appendingPathComponent("fixed_pooler.f32"),
            count: (tokens / config.mergeUnit) * config.outHiddenSize)

        if let rgb = try? Data(contentsOf: oracle.appendingPathComponent("image.rgb")) {
            // `patches.f32` is the oracle's bf16-rounded tower input, so it is
            // not the layout oracle. `patches_f32.f32` is the processor's own
            // float32 output: the Swift preprocessor must reproduce it exactly,
            // and the bf16 rounding is the model's to do, not the layout's.
            let processorExpected = try Self.readFloats(
                oracle.appendingPathComponent("patches_f32.f32"),
                count: tokens * config.patchElements)
            let processor = try VisionPreprocessor.patches(
                rgb: Array(rgb), width: 256, height: 256, config: config)
            #expect(processor.grid.gridHeight == 16)
            #expect(processor.grid.gridWidth == 16)
            #expect(processor.patches.count == processorExpected.count)
            var processorMax: Float = 0
            for index in 0..<processorExpected.count {
                processorMax = max(
                    processorMax, abs(processor.patches[index] - processorExpected[index]))
            }
            #expect(processorMax < 1e-5, "patch layout diff \(processorMax)")
        }

        let store = try VisionWeightStore(path: weights)
        let tower = try VisionTower(config: config, store: store)
        let output = try tower.forward(
            patches: patches, tokens: tokens,
            positionIndices: indices, positionWeights: positionWeights,
            positionIDs: positionIDs)

        #expect(output.count == expected.count)
        var maximum: Float = 0
        var total: Float = 0
        for index in 0..<output.count {
            let delta = abs(output[index] - expected[index])
            maximum = max(maximum, delta)
            total += delta
        }
        let mean = total / Float(output.count)
        print("vision tower: max |diff| \(maximum), mean |diff| \(mean)")
        // The oracle is the reference's BF16/FP32 path; this port is FP32.
        // The bound is a regression guard, not a bit-identity claim.
        #expect(mean < 0.01, "mean absolute difference \(mean)")
        #expect(maximum < 0.5, "maximum absolute difference \(maximum)")
    }

    @Test(.enabled(if: enabled))
    func thePositionSamplerMatchesTheReference() throws {
        let environment = ProcessInfo.processInfo.environment
        let oracle = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_VISION_ORACLE"]))
        // The Qwen 4 vision config sets `interpolation_align_corners: true`;
        // the reference sampler's own default is false, so passing the model's
        // value is what makes this an oracle rather than a guess.
        let sampler = try VisionPositions.sampler(
            plane: VisionPositions.Plane(height: 16, width: 16, temporal: 1),
            side: 48, merge: 2, alignCorners: true)
        let expectedIndices = try Self.readInts(
            oracle.appendingPathComponent("pos_indices.i32"), count: 256 * 4)
        let expectedWeights = try Self.readFloats(
            oracle.appendingPathComponent("pos_weights.f32"), count: 256 * 4)
        let expectedPositions = try Self.readInts(
            oracle.appendingPathComponent("position_ids.i32"), count: 256 * 2)
        #expect(sampler.indices == expectedIndices)
        #expect(sampler.positionIDs == expectedPositions)
        for index in 0..<expectedWeights.count {
            #expect(
                abs(sampler.weights[index] - expectedWeights[index]) < 1e-6,
                "weight \(index): \(sampler.weights[index]) vs \(expectedWeights[index])")
        }
    }

    /// Decode + `smart_resize` + PIL bicubic, against the PIL backend's own
    /// output for a 300×200 image (smart-resized to 320×224, grid 14×20).
    @Test(.enabled(if: enabled))
    func theDecodedImageMatchesThePILProcessor() throws {
        let environment = ProcessInfo.processInfo.environment
        let oracle = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_VISION_ORACLE"]))
        let data = try Data(
            contentsOf: oracle.appendingPathComponent("image300x200.png"))
        let config = VisionTowerConfig(
            depth: 27, hiddenSize: 1152, numHeads: 16, intermediateSize: 4304,
            patchSize: 16, temporalPatchSize: 2, spatialMergeSize: 2,
            positionEmbeddings: 2304, outHiddenSize: 2048, ropeTheta: 10_000,
            layerNormEps: 1e-6, positionAlignCorners: true)
        let decoded = try VisionImage.decode(data)
        #expect(decoded.width == 300)
        #expect(decoded.height == 200)
        let referenceRGB = try Data(
            contentsOf: oracle.appendingPathComponent("image300x200.rgb"))
        #expect(decoded.bytes == Array(referenceRGB))

        let result = try VisionImage.patches(data: data, config: config)
        #expect(result.grid.gridHeight == 14)
        #expect(result.grid.gridWidth == 20)
        let expected = try Self.readFloats(
            oracle.appendingPathComponent("patches_300x200_pil.f32"),
            count: 280 * config.patchElements)
        #expect(result.patches.count == expected.count)
        var maximum: Float = 0
        var total: Float = 0
        for index in 0..<expected.count {
            let delta = abs(result.patches[index] - expected[index])
            maximum = max(maximum, delta)
            total += delta
        }
        print("image processor: max |diff| \(maximum), mean \(total / Float(expected.count))")
        // PIL's coefficient table is 22-bit fixed point; a float port rounds
        // within one 8-bit step (1/127.5 in normalised units).
        #expect(maximum < 1.0 / 127.5)
    }

    @Test func thePatchLayoutMatchesTheProcessorOrder() throws {
        let config = VisionTowerConfig(
            depth: 1, hiddenSize: 4, numHeads: 1, intermediateSize: 4,
            patchSize: 2, temporalPatchSize: 2, spatialMergeSize: 2,
            positionEmbeddings: 4, outHiddenSize: 4)
        // A 4×4 image with byte value 3*(row*4+column)+channel.
        var rgb = [UInt8](repeating: 0, count: 4 * 4 * 3)
        for row in 0..<4 {
            for column in 0..<4 {
                for channel in 0..<3 {
                    rgb[(row * 4 + column) * 3 + channel] =
                        UInt8((row * 4 + column) * 3 + channel)
                }
            }
        }
        let result = try VisionPreprocessor.patches(
            rgb: rgb, width: 4, height: 4, config: config)
        #expect(result.grid.gridHeight == 2)
        #expect(result.grid.gridWidth == 2)
        #expect(result.patches.count == 4 * config.patchElements)
        // The first merge group is the four pixels (0,0),(0,1),(1,0),(1,1),
        // each flattened as channel 0, temporal 0, patch row/column; the
        // temporal twin follows the whole 2×2 patch of that pixel.
        #expect(result.patches[0] == Float(rgb[0]) / 127.5 - 1)
        #expect(result.patches[1] == Float(rgb[3]) / 127.5 - 1)
        #expect(result.patches[2] == Float(rgb[12]) / 127.5 - 1)
        #expect(result.patches[3] == Float(rgb[15]) / 127.5 - 1)
        #expect(result.patches[4] == Float(rgb[0]) / 127.5 - 1)
    }

    private static func readFloats(_ url: URL, count: Int) throws -> [Float] {
        let data = try Data(contentsOf: url)
        try #require(data.count == count * MemoryLayout<Float>.size)
        return data.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: Float.self))
        }
    }

    private static func readInts(_ url: URL, count: Int) throws -> [Int32] {
        let data = try Data(contentsOf: url)
        try #require(data.count == count * MemoryLayout<Int32>.size)
        return data.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: Int32.self))
        }
    }
}

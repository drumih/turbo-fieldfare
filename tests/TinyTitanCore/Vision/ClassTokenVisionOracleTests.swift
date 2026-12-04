import Foundation
import Testing
@testable import TinyTitanCore

/// Model-gated oracle for the class-token tower (Inkling 2 Mini's ViT):
///
///     TINYTITAN_INKLING_VISION_WEIGHTS=models/.vision/inkling-2-mini/vision_weights.safetensors \
///     TINYTITAN_INKLING_VISION_ORACLE=.build/inkling-vision-oracle \
///       swift test --no-parallel --filter ClassTokenVisionOracleTests
///
/// The reference is `Inkling2VisionModel` with the sidecar mapped to its state
/// dict (zero missing/unexpected) and the PIL-free reference processor.
@Suite("Class-token vision oracle")
struct ClassTokenVisionOracleTests {
    private static var enabled: Bool {
        let environment = ProcessInfo.processInfo.environment
        return environment["TINYTITAN_INKLING_VISION_WEIGHTS"] != nil
            && environment["TINYTITAN_INKLING_VISION_ORACLE"] != nil
    }

    private static let config = ClassTokenVisionConfig(
        depth: 23, hiddenSize: 1_024, numHeads: 16, intermediateSize: 4_096,
        patchSize: 20, mergeSize: 2, positionGridSide: 32,
        projectionHidden: 4_096, textHidden: 2_304,
        layerNormEps: 1e-5, ropeTheta: 10_000)

    @Test(.enabled(if: enabled))
    func theNativeTowerReproducesTheReferencePooler() throws {
        let environment = ProcessInfo.processInfo.environment
        let weights = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_INKLING_VISION_WEIGHTS"]))
        let oracle = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_INKLING_VISION_ORACLE"]))
        let image = try Data(
            contentsOf: oracle.appendingPathComponent("image300x200.png"))

        // Preprocessing is exact: pad to 40-pixel blocks, cut one token per
        // block, normalise with the checkpoint's ±0.5.
        let decoded = try VisionImage.decode(image)
        let processed = try ClassTokenVisionPreprocessor.pixelValues(
            rgb: decoded.bytes, width: decoded.width, height: decoded.height,
            config: Self.config)
        #expect(processed.gridHeight == 5)
        #expect(processed.gridWidth == 8)
        let expectedPixels = try Self.readFloats(
            oracle.appendingPathComponent("patches.f32"),
            count: 40 * 40 * 40 * 3)
        var pixelMax: Float = 0
        for index in 0..<expectedPixels.count {
            pixelMax = max(pixelMax, abs(processed.pixelValues[index] - expectedPixels[index]))
        }
        #expect(pixelMax < 1e-6, "preprocessing diff \(pixelMax)")

        let encoded = try ClassTokenVisionEncoder.encode(
            image: image, sidecar: weights, config: Self.config)
        let tokens = 40
        let expected = try Self.readFloats(
            oracle.appendingPathComponent("pooler.f32"),
            count: tokens * Self.config.textHidden)
        #expect(encoded.tokenCount == tokens)
        #expect(encoded.hiddenSize == Self.config.textHidden)
        #expect(encoded.rows.count == expected.count)
        var maximum: Float = 0
        var total: Float = 0
        for index in 0..<expected.count {
            let delta = abs(encoded.rows[index] - expected[index])
            maximum = max(maximum, delta)
            total += delta
        }
        let mean = total / Float(expected.count)
        print("class-token tower: max |diff| \(maximum), mean |diff| \(mean)")
        #expect(mean < 0.01, "mean absolute difference \(mean)")
        #expect(maximum < 0.5, "maximum absolute difference \(maximum)")
    }

    /// The patch-grid interpolation and rotary positions for the 5×8 token
    /// grid (a 10×16 patch grid): if these differ, every downstream row does.
    @Test(.enabled(if: enabled))
    func thePositionSamplerMatchesTheReference() throws {
        let environment = ProcessInfo.processInfo.environment
        let oracle = URL(
            fileURLWithPath: try #require(environment["TINYTITAN_INKLING_VISION_ORACLE"]))
        let sampler = try VisionPositions.sampler(
            plane: VisionPositions.Plane(height: 10, width: 16, temporal: 1),
            side: 32, merge: 2, alignCorners: false)
        let expectedIndices = try Self.readInts(
            oracle.appendingPathComponent("pos_indices.i32"), count: 160 * 4)
        let expectedWeights = try Self.readFloats(
            oracle.appendingPathComponent("pos_weights.f32"), count: 160 * 4)
        let expectedPositions = try Self.readInts(
            oracle.appendingPathComponent("position_ids.i32"), count: 160 * 2)
        #expect(sampler.indices == expectedIndices)
        #expect(sampler.positionIDs == expectedPositions)
        for index in 0..<expectedWeights.count {
            #expect(abs(sampler.weights[index] - expectedWeights[index]) < 1e-6)
        }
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

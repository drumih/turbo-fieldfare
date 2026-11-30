import Foundation
import Testing

@testable import TinyTitanCore

@Suite struct GoldenCaptureManifestTests {
    private func manifest() -> GoldenCaptureManifest {
        GoldenCaptureManifest(
            promptTokenIDs: [91, 4, 91, 17],
            generatedTokenIDs: [8, 3, 151_645],
            stopReason: "eos",
            activationPositions: [0, 3, 9],
            configuration: GoldenCaptureConfiguration(
                maxNewTokens: 3, temperature: 0, topK: nil, topP: 1,
                repetitionPenalty: 1, presencePenalty: 0, seed: 7,
                stopStrings: ["END"]),
            runtime: GoldenCaptureRuntimeConfiguration(
                contextWindow: 32_768, prefillChunk: "32", kvCacheBits: 8,
                ropeScaling: "none", thinkingMode: "off", reasoningEffort: nil,
                captureLayerLimit: 47, captureAllLayers: true,
                qsaBudget: 2_048, qsaGPUSelect: "0"),
            provenance: GoldenCaptureProvenance(
                engine: "TinyTitan", sourceRevision: "9d8f4427",
                modelID: "synthetic", modelPath: "/fixture/model"))
    }

    @Test func orderedTokenIDsAndTerminalStopSurviveJSONRoundTrip() throws {
        let value = manifest()
        let data = try JSONEncoder().encode(value)
        let decoded = try JSONDecoder().decode(GoldenCaptureManifest.self, from: data)
        #expect(decoded.promptTokenIDs == [91, 4, 91, 17])
        #expect(decoded.generatedTokenIDs == [8, 3, 151_645])
        #expect(decoded.generatedTokenCount == 3)
        #expect(decoded.stopReason == "eos")
        #expect(decoded.stopPosition == 6)
        let object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(object["schema_version"] as? Int == 1)
        #expect(object["prompt_token_ids"] != nil)
        #expect(object["generated_token_ids"] != nil)
        #expect(object["generated_token_count"] as? Int == 3)
        #expect(object["stop_position"] as? Int == 6)
        #expect(object["configuration"] != nil)
        #expect(object["provenance"] != nil)
        #expect(object["runtime"] != nil)
        #expect(decoded.runtime.captureLayerLimit == 47)
        #expect(decoded.runtime.qsaBudget == 2_048)
    }

    @Test func tokenIDParserPreservesOrderAndRejectsInvalidInput() throws {
        #expect(try GoldenCaptureManifest.parseOrderedTokenIDs("9,2,9,0") == [9, 2, 9, 0])
        #expect(throws: GoldenCaptureError.self) {
            _ = try GoldenCaptureManifest.parseOrderedTokenIDs("9,,2")
        }
        #expect(throws: GoldenCaptureError.self) {
            _ = try GoldenCaptureManifest.parseOrderedTokenIDs("")
        }
    }

    @Test func manifestValidationRejectsCountAndPositionInconsistencies() throws {
        var wrongCount = manifest()
        wrongCount.generatedTokenIDs.removeLast()
        #expect(throws: GoldenCaptureError.self) { try wrongCount.validate() }
        var wrongPositions = manifest()
        wrongPositions.activationPositions = [3, 0, 3]
        #expect(throws: GoldenCaptureError.self) { try wrongPositions.validate() }
        var negativeID = manifest()
        negativeID.promptTokenIDs = [0, -1]
        #expect(throws: GoldenCaptureError.self) { try negativeID.validate() }
        var wrongStop = manifest()
        wrongStop.stopReason = "notAStopReason"
        #expect(throws: GoldenCaptureError.self) { try wrongStop.validate() }
    }

    @Test func completionManifestWriteFailurePropagates() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".build/golden-capture-tests/\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let blocked = root.appendingPathComponent("blocked")
        try Data("not a directory".utf8).write(to: blocked)
        #expect(throws: (any Error).self) {
            try manifest().write(to: blocked.appendingPathComponent("manifest.json"))
        }
    }
}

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
                contextWindow: 32_768, prefillChunk: "1", kvCacheBits: 16,
                ropeScaling: "none", thinkingMode: "off", reasoningEffort: nil,
                captureLayerLimit: 47, captureAllLayers: true,
                qsaBudget: 2_048, qsaGPUSelect: "0",
                sequentialHCPrefill: true, captureByteBudget: 65_536),
            provenance: GoldenCaptureProvenance(
                engine: "TinyTitan", sourceRevision: "9d8f4427",
                modelID: "synthetic", modelPath: "/fixture/model",
                sourceSnapshotHash: "sha256:" + String(repeating: "a", count: 64),
                installManifestSHA256: String(repeating: "b", count: 64)),
            artifacts: [
                GoldenCaptureArtifact(
                    relativePath: "pos0/decisions.json", byteCount: 3,
                    sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
            ])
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
        #expect(decoded.runtime.kvCacheBits == 16)
        #expect(decoded.runtime.prefillChunk == "1")
        #expect(decoded.runtime.sequentialHCPrefill)
        #expect(decoded.runtime.captureByteBudget == 65_536)
        #expect(
            decoded.provenance.sourceSnapshotHash == "sha256:" + String(repeating: "a", count: 64))
        #expect(decoded.provenance.installManifestSHA256 == String(repeating: "b", count: 64))
        #expect(decoded.artifacts.map(\.relativePath) == ["pos0/decisions.json"])
        #expect(object["artifacts"] != nil)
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

    @Test func frozenCaptureHashesFilesAndRequiresEveryProbeRecord() throws {
        let root = try captureRootWithDecision(ple: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let probe = root.appendingPathComponent("pos0")
        try Data("abc".utf8).write(to: probe.appendingPathComponent("token.txt"))
        let artifacts = try GoldenCaptureArtifact.freeze(root: root, requiredPositions: [0])
        let token = try #require(artifacts.first(where: { $0.relativePath == "pos0/token.txt" }))
        #expect(token.byteCount == 3)
        #expect(token.sha256 == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        #expect(throws: GoldenCaptureError.self) {
            _ = try GoldenCaptureArtifact.freeze(root: root, requiredPositions: [0, 2])
        }
    }

    @Test func frozenCaptureRequiresPLEForEveryExecutedPosition() throws {
        let root = try captureRootWithDecision(ple: false)
        defer { try? FileManager.default.removeItem(at: root) }
        #expect(throws: GoldenCaptureError.self) {
            _ = try GoldenCaptureArtifact.freeze(
                root: root, requiredPositions: [], requiredDecisionPositions: [0],
                pleLayers: [2])
        }
    }

    @Test func frozenCaptureRequiresDecisionsBeyondProbePositions() throws {
        let root = try captureRootWithDecision(ple: false)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.removeItem(
            at: root.appendingPathComponent("pos0/decisions.json"))
        #expect(throws: GoldenCaptureError.self) {
            _ = try GoldenCaptureArtifact.freeze(
                root: root, requiredPositions: [], requiredDecisionPositions: [0])
        }
    }

    @Test func frozenCaptureRejectsDecisionFromAnotherRun() throws {
        let root = try captureRootWithDecision(runID: "stale-run", ple: false)
        defer { try? FileManager.default.removeItem(at: root) }
        #expect(throws: GoldenCaptureError.self) {
            _ = try GoldenCaptureArtifact.freeze(
                root: root, requiredPositions: [], requiredDecisionPositions: [0])
        }
    }

    @Test func frozenCaptureRequiresRawGateAndUpForEveryEnabledSlot() throws {
        let root = try captureRootWithDecision(ple: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let probe = root.appendingPathComponent("pos0")
        try Data("abc".utf8).write(to: probe.appendingPathComponent("token.txt"))
        for slot in 0..<2 {
            for kind in ["gate", "up"] {
                try Data(repeating: 0, count: 8).write(
                    to: probe.appendingPathComponent("moe_layer2_slot\(slot)_\(kind).f32"))
            }
        }
        let artifacts = try GoldenCaptureArtifact.freeze(
            root: root, requiredPositions: [0],
            moeGateUpLayers: [2], moeGateUpSlots: 2)
        #expect(
            artifacts.contains(where: {
                $0.relativePath == "pos0/moe_layer2_slot1_gate.f32" && $0.byteCount == 8
            }))
        try FileManager.default.removeItem(
            at: probe.appendingPathComponent("moe_layer2_slot1_up.f32"))
        #expect(throws: GoldenCaptureError.self) {
            _ = try GoldenCaptureArtifact.freeze(
                root: root, requiredPositions: [0],
                moeGateUpLayers: [2], moeGateUpSlots: 2)
        }
    }

    @Test func frozenManifestRejectsMissingHashes() throws {
        var missing = manifest()
        missing.provenance.installManifestSHA256 = nil
        #expect(throws: GoldenCaptureError.self) {
            try missing.writeFrozen(to: URL(fileURLWithPath: "/unused"))
        }
    }

    private func captureRootWithDecision(
        runID: String = "current-run", ple: Bool
    ) throws -> URL {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".build/golden-capture-tests/\(UUID().uuidString)")
        let probe = root.appendingPathComponent("pos0")
        try FileManager.default.createDirectory(at: probe, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: ["run_id": "current-run"]).write(
            to: root.appendingPathComponent("capture-run.json"))
        var decision: [String: Any] = [
            "run_id": runID, "position": 0, "input_token_id": 91,
            "routes": [], "qsa": [],
        ]
        if ple { decision["ple"] = ["input_token_id": 91, "row_ids": [4, 17]] }
        try JSONSerialization.data(withJSONObject: decision).write(
            to: probe.appendingPathComponent("decisions.json"))
        return root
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

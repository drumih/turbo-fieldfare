import Foundation
import Testing
import TinyTitanCore

@testable import Qwen38FlashNext

@Suite struct GoldenCaptureDecisionTests {
    private func root() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".build/golden-capture-tests/\(UUID().uuidString)")
    }

    @Test func probeRouterWritesExactIDsFP16WeightsAndFP32Logits() throws {
        let directory = root()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = try GoldenCaptureStore(
            root: directory, positions: ActivationDumpPositionSet([2]), maxBytes: 4_096)
        try store.captureRouter(
            layer: 4, position: 2, expertIDs: [7, 3],
            weights: [Float16(0.25), Float16(-1.5)],
            logits: [0.5, -2, 3.25, 0, 0, 0, 0, 0])

        let ids = try Data(contentsOf: directory.appendingPathComponent("pos2/router_layer4.u32"))
        let weights = try Data(
            contentsOf: directory.appendingPathComponent("pos2/router_layer4.f16"))
        let logits = try Data(
            contentsOf: directory.appendingPathComponent("pos2/router_layer4.f32"))
        #expect(ids == Data([7, 0, 0, 0, 3, 0, 0, 0]))
        #expect(weights == Data([0x00, 0x34, 0x00, 0xbe]))
        #expect(logits.count == 32)
        let decodedLogits = logits.withUnsafeBytes { raw in
            raw.bindMemory(to: Float.self).map { $0 }
        }
        #expect(decodedLogits == [0.5, -2, 3.25, 0, 0, 0, 0, 0])
    }

    @Test func nonprobeRouterKeepsOnlyCompactDecision() throws {
        let directory = root()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = try GoldenCaptureStore(
            root: directory, positions: ActivationDumpPositionSet([9]), maxBytes: 4_096)
        try store.captureRouter(
            layer: 1, position: 2, expertIDs: [8, 5],
            weights: [Float16(0.5), Float16(0.25)],
            logits: [1, 2, 3, 0, 0, 0, 0, 0, 0])

        #expect(
            !FileManager.default.fileExists(
                atPath: directory.appendingPathComponent("pos2/router_layer1.u32").path))
        #expect(
            !FileManager.default.fileExists(
                atPath: directory.appendingPathComponent("pos2/router_layer1.f16").path))
        #expect(
            !FileManager.default.fileExists(
                atPath: directory.appendingPathComponent("pos2/router_layer1.f32").path))
        let data = try Data(contentsOf: directory.appendingPathComponent("pos2/decisions.json"))
        let object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let routes = try #require(object["routes"] as? [[String: Any]])
        #expect(routes.count == 1)
        #expect(routes[0]["expert_ids"] as? [Int] == [8, 5])
        #expect(object["position"] as? Int == 2)
    }

    @Test func qsaAndPLERecordsPreserveExactDiscreteDecisions() throws {
        let directory = root()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = try GoldenCaptureStore(
            root: directory, positions: ActivationDumpPositionSet([2]), maxBytes: 8_192)
        try store.captureQSA(
            QSASelectionCapture(
                layer: 11, position: 2, mask: [1, 0, 1],
                compactIndices: [0, 2], compactCount: 2,
                scores: [3.5, -1], cutMargin: 4.5, tiedBlocks: []))
        try store.capturePLE(position: 2, inputTokenID: 91, rowIDs: [17, 4, 17])

        let decisions =
            try JSONSerialization.jsonObject(
                with: Data(contentsOf: directory.appendingPathComponent("pos2/decisions.json"))
            ) as? [String: Any]
        let qsa = try #require(decisions?["qsa"] as? [[String: Any]])
        #expect(qsa[0]["selected_cell_ids"] as? [Int] == [0, 2])
        let ple = try #require(decisions?["ple"] as? [String: Any])
        #expect(ple["input_token_id"] as? Int == 91)
        #expect(ple["row_ids"] as? [Int] == [17, 4, 17])
        let probePLE =
            try JSONSerialization.jsonObject(
                with: Data(contentsOf: directory.appendingPathComponent("pos2/ple.json"))
            ) as? [String: Any]
        #expect(probePLE?["row_ids"] as? [Int] == [17, 4, 17])
    }

    @Test func captureFailsClosedOnUnsortedMissingOrInvalidData() throws {
        let store = try GoldenCaptureStore(
            root: root(), positions: ActivationDumpPositionSet([0]), maxBytes: 1_024)
        #expect(throws: GoldenCaptureError.self) {
            try store.captureRouter(
                layer: 0, position: 0, expertIDs: [2], weights: [], logits: [0, 1])
        }
        #expect(throws: GoldenCaptureError.self) {
            try store.captureRouter(
                layer: 0, position: 0, expertIDs: [3], weights: [1], logits: [0, 1])
        }
        #expect(throws: GoldenCaptureError.self) {
            try store.captureQSA(
                QSASelectionCapture(
                    layer: 0, position: 0, mask: [1, 0, 1],
                    compactIndices: [2, 0], compactCount: 2,
                    scores: [1], cutMargin: nil, tiedBlocks: []))
        }
        #expect(throws: GoldenCaptureError.self) {
            try store.capturePLE(position: 0, inputTokenID: -1, rowIDs: [4])
        }
    }

    @Test func denseChunkCaptureUsesEachRowsOwnScoreBlock() throws {
        let scores: [Float] = [10, 11, 20, 21, 30, 31]
        #expect(
            try QSADenseCaptureScores.row(
                scores, row: 0, rowCount: 3, blocksPerRow: 2, blockCount: 2) == [10, 11])
        #expect(
            try QSADenseCaptureScores.row(
                scores, row: 1, rowCount: 3, blocksPerRow: 2, blockCount: 2) == [20, 21])
        #expect(
            try QSADenseCaptureScores.row(
                scores, row: 2, rowCount: 3, blocksPerRow: 2, blockCount: 1) == [30])
    }

    @Test func captureRootCannotBeReused() throws {
        let directory = root()
        defer { try? FileManager.default.removeItem(at: directory) }
        _ = try GoldenCaptureStore(
            root: directory, positions: ActivationDumpPositionSet([0]), maxBytes: 1_024)
        #expect(throws: GoldenCaptureError.self) {
            _ = try GoldenCaptureStore(
                root: directory, positions: ActivationDumpPositionSet([0]), maxBytes: 1_024)
        }
    }

    @Test func prefillScratchReservesOneFP32LogitRowPerToken() {
        let layout = PrefillChunkScratchLayout(config: .qwen38FlashNext, chunkTokens: 3)
        #expect(layout.routeLogitElements == 3 * 512)
        #expect(
            layout.sharedMetadataBytes
                == 3 * 10 * MemoryLayout<UInt32>.stride
                + 3 * 10 * MemoryLayout<Float16>.stride
                + 3 * 512 * MemoryLayout<Float>.stride)
    }

    @Test func rawGateUpCaptureSplitsSlotMajorFP32BuffersInOrder() throws {
        let directory = root()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = try GoldenCaptureStore(
            root: directory, positions: ActivationDumpPositionSet([3]), maxBytes: 4_096)
        try store.captureRawGateUp(
            layer: 2, position: 3, slotCount: 2,
            gate: [0.5, -1, 2.5, 3], up: [4, 5, -6, 7])

        let expected: [(Int, [Float], [Float])] = [
            (0, [0.5, -1], [4, 5]), (1, [2.5, 3], [-6, 7]),
        ]
        for (slot, expectedGate, expectedUp) in expected {
            let gate = try Data(
                contentsOf: directory.appendingPathComponent(
                    "pos3/moe_layer2_slot\(slot)_gate.f32"))
            let up = try Data(
                contentsOf: directory.appendingPathComponent(
                    "pos3/moe_layer2_slot\(slot)_up.f32"))
            #expect(
                gate.withUnsafeBytes { $0.bindMemory(to: Float.self).map { $0 } } == expectedGate)
            #expect(up.withUnsafeBytes { $0.bindMemory(to: Float.self).map { $0 } } == expectedUp)
        }
        #expect(throws: GoldenCaptureError.self) {
            try store.captureRawGateUp(
                layer: 2, position: 3, slotCount: 2, gate: [1, 2, 3], up: [3, 4, 5])
        }
        #expect(throws: GoldenCaptureError.self) {
            try store.captureRawGateUp(
                layer: 2, position: 3, slotCount: 0, gate: [], up: [])
        }
        #expect(throws: GoldenCaptureError.self) {
            try store.captureRawGateUp(
                layer: 2, position: 4, slotCount: 1, gate: [1], up: [2])
        }
    }

    @Test func captureBudgetExhaustionPreventsTheWrite() throws {
        let directory = root()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = try GoldenCaptureStore(
            root: directory, positions: ActivationDumpPositionSet([0]), maxBytes: 8)
        let target = directory.appendingPathComponent("pos0/probe.f16")
        #expect(throws: GoldenCaptureError.self) {
            try store.write(Data(repeating: 1, count: 9), relativePath: "pos0/probe.f16")
        }
        #expect(!FileManager.default.fileExists(atPath: target.path))
        #expect(throws: GoldenCaptureError.self) {
            _ = try GoldenCaptureStore(
                root: directory, positions: ActivationDumpPositionSet([0]), maxBytes: 0)
        }
    }
}

import Foundation
import Testing
import TinyTitanCore

@testable import Qwen38FlashNext

@Suite struct GoldenCaptureSelectionTests {
    @Test func arbitraryPositionsAreSortedAndSelectedExactly() throws {
        let positions = try ActivationDumpPositionSet([9, 0, 3, 9])
        #expect(positions.sorted == [0, 3, 9])
        #expect(positions.contains(0))
        #expect(positions.contains(3))
        #expect(!positions.contains(1))
        #expect(throws: GoldenCaptureError.self) {
            _ = try ActivationDumpPositionSet([-1])
        }
        let parsed = try ActivationDumpPositionSet.fromEnvironment([
            "TINYTITAN_ACT_DUMP_POSITION_SET": "9,0,3,9"
        ])
        #expect(parsed.sorted == [0, 3, 9])
    }

    @Test func qsaBoundarySerializationIncludesDenseMaskAndAllSelections() throws {
        let captures = [
            QSASelectionCapture(
                layer: 3, position: 5, mask: [1, 1, 1, 1, 1, 1],
                compactIndices: [0, 1, 2, 3, 4, 5], compactCount: 6,
                scores: [0.25], cutMargin: nil, tiedBlocks: []),
            QSASelectionCapture(
                layer: 7, position: 9, mask: [1, 0, 1, 1],
                compactIndices: [0, 2, 3], compactCount: 3,
                scores: [1.5, 1.5, -2], cutMargin: 0, tiedBlocks: [[0, 1]]),
        ]
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".build/golden-capture-tests/\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = QSACaptureWriter(root: root)
        for capture in captures { try writer.write(capture) }
        let dense = root.appendingPathComponent("pos5/qsa_layer3.json")
        let sparse = root.appendingPathComponent("pos9/qsa_layer7.json")
        let denseDecoded = try JSONDecoder().decode(
            QSASelectionCapture.self, from: Data(contentsOf: dense))
        let sparseDecoded = try JSONDecoder().decode(
            QSASelectionCapture.self, from: Data(contentsOf: sparse))
        #expect(denseDecoded.mask == [1, 1, 1, 1, 1, 1])
        #expect(denseDecoded.compactCount == 6)
        #expect(sparseDecoded.cutMargin == 0)
        #expect(sparseDecoded.tiedBlocks == [[0, 1]])
        #expect(sparseDecoded.layer == 7)
    }

    @Test func qsaCaptureWriteFailurePropagates() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".build/golden-capture-tests/\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let position = root.appendingPathComponent("pos2")
        try Data("file".utf8).write(to: position)
        let writer = QSACaptureWriter(root: root)
        #expect(throws: (any Error).self) {
            try writer.write(
                QSASelectionCapture(
                    layer: 3, position: 2, mask: [1], compactIndices: [0],
                    compactCount: 1, scores: [], cutMargin: nil, tiedBlocks: []))
        }
    }

    @Test func prefillTokenCaptureCoversEverySelectedRowAcrossChunks() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".build/golden-capture-tests/\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let positions = try ActivationDumpPositionSet([0, 2, 3])
        try positions.writeTokens([10, 11], startPosition: 0, root: root)
        try positions.writeTokens([12, 13], startPosition: 2, root: root)
        for (position, token) in [0: 10, 2: 12, 3: 13] {
            let text = try String(
                contentsOf: root.appendingPathComponent("pos\(position)/token.txt"),
                encoding: .utf8)
            #expect(text == "\(token)\n")
        }
        #expect(
            !FileManager.default.fileExists(
                atPath: root.appendingPathComponent("pos1/token.txt").path))
    }

    @Test func generatedIDsIncludeTerminalStopInOrder() {
        let result = Qwen38FlashNext.RawDecodeResult(
            prefillTokens: 2, cachedPromptTokens: 0, computedPrefillTokens: 2,
            prefillSeconds: 0, newTokens: 3, decodeSeconds: 0, reason: .eos,
            kvPosition: 4, kvBackedTokenIDs: [11, 7, 42, 99],
            uncommittedBoundaryTokenIDs: [151_645])
        #expect(result.generatedTokenIDs == [42, 99, 151_645])
    }
}

import Foundation
import TinyTitanCore

final class GoldenCaptureStore {
    struct RouteDecision: Codable, Equatable, Sendable {
        let layer: Int
        let expertIDs: [UInt32]

        enum CodingKeys: String, CodingKey {
            case layer, expertIDs = "expert_ids"
        }
    }

    struct QSADecision: Codable, Equatable, Sendable {
        let layer: Int
        let selectedCellIDs: [UInt32]

        enum CodingKeys: String, CodingKey {
            case layer, selectedCellIDs = "selected_cell_ids"
        }
    }

    struct PLEDecision: Codable, Equatable, Sendable {
        let inputTokenID: Int32
        let rowIDs: [UInt32]

        enum CodingKeys: String, CodingKey {
            case inputTokenID = "input_token_id", rowIDs = "row_ids"
        }
    }

    struct PositionDecision: Codable, Equatable, Sendable {
        let runID: String
        let position: Int
        var inputTokenID: Int32?
        var routes: [RouteDecision] = []
        var qsa: [QSADecision] = []
        var ple: PLEDecision?

        enum CodingKeys: String, CodingKey {
            case runID = "run_id", position, inputTokenID = "input_token_id", routes, qsa, ple
        }
    }

    let root: URL
    let positions: ActivationDumpPositionSet
    let maxBytes: Int
    let runID = UUID().uuidString
    private var usedBytes = 0
    private var fileSizes: [String: Int] = [:]
    private var decisions: [Int: PositionDecision] = [:]

    init(root: URL, positions: ActivationDumpPositionSet, maxBytes: Int) throws {
        guard maxBytes > 0 else {
            throw GoldenCaptureError.invalidManifest("capture byte budget must be positive")
        }
        self.root = root
        self.positions = positions
        self.maxBytes = maxBytes
        let manager = FileManager.default
        var isDirectory: ObjCBool = false
        if manager.fileExists(atPath: root.path, isDirectory: &isDirectory) {
            guard isDirectory.boolValue,
                try manager.contentsOfDirectory(atPath: root.path).isEmpty
            else {
                throw GoldenCaptureError.invalidManifest("capture root must be new or empty")
            }
        } else {
            try manager.createDirectory(at: root, withIntermediateDirectories: true)
        }
        let identity = try JSONEncoder().encode(["run_id": runID])
        try identity.write(
            to: root.appendingPathComponent("capture-run.json"), options: .atomic)
    }

    static func fromEnvironment(
        root: URL, positions: ActivationDumpPositionSet, environment: [String: String]
    ) throws -> GoldenCaptureStore {
        guard let raw = environment["TINYTITAN_ACT_DUMP_MAX_BYTES"],
            let maxBytes = Int(raw), maxBytes > 0
        else {
            throw GoldenCaptureError.invalidManifest(
                "TINYTITAN_ACT_DUMP_MAX_BYTES must be a positive integer")
        }
        return try GoldenCaptureStore(root: root, positions: positions, maxBytes: maxBytes)
    }

    func write(_ data: Data, relativePath: String) throws {
        guard !relativePath.isEmpty, !relativePath.hasPrefix("/"),
            !relativePath.split(separator: "/").contains("..")
        else {
            throw GoldenCaptureError.invalidManifest("unsafe capture path \(relativePath)")
        }
        let previous = try existingSize(relativePath: relativePath)
        let newUsed = usedBytes - previous + data.count
        guard newUsed >= 0, newUsed <= maxBytes else {
            throw GoldenCaptureError.captureBudgetExhausted(
                path: relativePath, requested: data.count,
                remaining: max(0, maxBytes - usedBytes + previous))
        }
        let target = root.appendingPathComponent(relativePath)
        try FileManager.default.createDirectory(
            at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: target, options: .atomic)
        usedBytes = newUsed
        fileSizes[relativePath] = data.count
    }

    func writeTokens(_ tokens: ArraySlice<Int32>, startPosition: Int) throws {
        for (offset, token) in tokens.enumerated() {
            let position = startPosition + offset
            try recordToken(token, position: position)
        }
    }

    func recordToken(_ token: Int32, position: Int) throws {
        guard token >= 0, position >= 0 else {
            throw GoldenCaptureError.missingCaptureData("negative token or position")
        }
        var record = try positionDecision(position)
        if let existing = record.inputTokenID, existing != token {
            throw GoldenCaptureError.missingCaptureData(
                "conflicting input token at position \(position)")
        }
        record.inputTokenID = token
        try save(record)
        if positions.contains(position) {
            try write(
                Data("\(token)\n".utf8), relativePath: "pos\(position)/token.txt")
        }
    }

    func captureRawGateUp(
        layer: Int,
        position: Int,
        slotCount: Int,
        gate: [Float],
        up: [Float]
    ) throws {
        guard layer >= 0, position >= 0, positions.contains(position),
            slotCount > 0, gate.count == up.count,
            gate.count.isMultiple(of: slotCount)
        else {
            throw GoldenCaptureError.missingCaptureData(
                "invalid raw gate/up capture at layer \(layer), position \(position)")
        }
        let width = gate.count / slotCount
        for slot in 0..<slotCount {
            let start = slot * width
            let end = start + width
            for (kind, values) in [("gate", gate), ("up", up)] {
                let data = values.withUnsafeBytes { raw in
                    Data(raw[start * MemoryLayout<Float>.stride..<end * MemoryLayout<Float>.stride])
                }
                try write(
                    data,
                    relativePath: "pos\(position)/moe_layer\(layer)_slot\(slot)_\(kind).f32")
            }
        }
    }

    func captureRouter(
        layer: Int, position: Int, expertIDs: [UInt32],
        weights: [Float16], logits: [Float]
    ) throws {
        guard layer >= 0, position >= 0, !expertIDs.isEmpty,
            expertIDs.count == weights.count, !logits.isEmpty,
            expertIDs.allSatisfy({ Int($0) < logits.count })
        else {
            throw GoldenCaptureError.missingCaptureData(
                "inconsistent router capture at layer \(layer), position \(position)")
        }
        var record = try positionDecision(position)
        guard !record.routes.contains(where: { $0.layer == layer }) else {
            throw GoldenCaptureError.missingCaptureData(
                "duplicate router capture at layer \(layer), position \(position)")
        }
        record.routes.append(RouteDecision(layer: layer, expertIDs: expertIDs))
        record.routes.sort { $0.layer < $1.layer }
        try save(record)
        guard positions.contains(position) else { return }
        let prefix = "pos\(position)/router_layer\(layer)"
        let idData = expertIDs.withUnsafeBytes { Data($0) }
        let weightData = weights.withUnsafeBytes { Data($0) }
        let logitData = logits.withUnsafeBytes { Data($0) }
        try write(idData, relativePath: prefix + ".u32")
        try write(weightData, relativePath: prefix + ".f16")
        try write(logitData, relativePath: prefix + ".f32")
    }

    func captureQSA(_ capture: QSASelectionCapture) throws {
        let expected = capture.mask.enumerated().compactMap { index, keep in
            keep == 1 ? UInt32(index) : nil
        }
        guard capture.layer >= 0, capture.position >= 0,
            capture.compactCount == capture.compactIndices.count,
            capture.compactIndices == expected,
            capture.mask.allSatisfy({ $0 == 0 || $0 == 1 }),
            !positions.contains(capture.position) || !capture.scores.isEmpty
        else {
            throw GoldenCaptureError.missingCaptureData(
                "inconsistent QSA capture at layer \(capture.layer), position \(capture.position)")
        }
        var record = try positionDecision(capture.position)
        guard !record.qsa.contains(where: { $0.layer == capture.layer }) else {
            throw GoldenCaptureError.missingCaptureData(
                "duplicate QSA capture at layer \(capture.layer), position \(capture.position)")
        }
        record.qsa.append(
            QSADecision(layer: capture.layer, selectedCellIDs: capture.compactIndices))
        record.qsa.sort { $0.layer < $1.layer }
        try save(record)
        guard positions.contains(capture.position) else { return }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try write(
            encoder.encode(capture),
            relativePath: "pos\(capture.position)/qsa_layer\(capture.layer).json")
    }

    func capturePLE(position: Int, inputTokenID: Int32, rowIDs: [UInt32]) throws {
        guard position >= 0, inputTokenID >= 0, !rowIDs.isEmpty else {
            throw GoldenCaptureError.missingCaptureData(
                "inconsistent PLE capture at position \(position)")
        }
        var record = try positionDecision(position)
        if let existing = record.inputTokenID, existing != inputTokenID {
            throw GoldenCaptureError.missingCaptureData(
                "PLE token disagrees with input at position \(position)")
        }
        let ple = PLEDecision(inputTokenID: inputTokenID, rowIDs: rowIDs)
        guard record.ple == nil || record.ple == ple else {
            throw GoldenCaptureError.missingCaptureData(
                "conflicting PLE capture at position \(position)")
        }
        record.inputTokenID = inputTokenID
        record.ple = ple
        try save(record)
        guard positions.contains(position) else { return }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try write(encoder.encode(ple), relativePath: "pos\(position)/ple.json")
    }

    private func positionDecision(_ position: Int) throws -> PositionDecision {
        guard position >= 0 else {
            throw GoldenCaptureError.missingCaptureData("negative decision position")
        }
        return decisions[position] ?? PositionDecision(runID: runID, position: position)
    }

    private func save(_ record: PositionDecision) throws {
        decisions[record.position] = record
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try write(
            encoder.encode(record),
            relativePath: "pos\(record.position)/decisions.json")
    }

    private func existingSize(relativePath: String) throws -> Int {
        if let size = fileSizes[relativePath] { return size }
        let path = root.appendingPathComponent(relativePath).path
        guard FileManager.default.fileExists(atPath: path) else { return 0 }
        let attributes = try FileManager.default.attributesOfItem(atPath: path)
        guard let size = attributes[.size] as? Int else {
            throw GoldenCaptureError.missingCaptureData(
                "cannot determine existing capture size at \(relativePath)")
        }
        usedBytes += size
        return size
    }
}

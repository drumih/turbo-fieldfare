import Foundation
import TinyTitanCore

struct ActivationDumpPositionSet: Equatable, Sendable {
    let sorted: [Int]

    init(_ positions: [Int]) throws {
        guard !positions.isEmpty, positions.allSatisfy({ $0 >= 0 }) else {
            throw GoldenCaptureError.invalidPositionSet(
                "positions must be non-negative and non-empty")
        }
        sorted = Array(Set(positions)).sorted()
    }

    init(first: Int, count: Int) throws {
        guard first >= 0, count > 0 else {
            throw GoldenCaptureError.invalidPositionSet(
                "first and count must describe a non-empty range")
        }
        try self.init(Array(first..<(first + count)))
    }

    static func fromEnvironment(
        _ environment: [String: String]
    ) throws -> ActivationDumpPositionSet {
        if let raw = environment["TINYTITAN_ACT_DUMP_POSITION_SET"] {
            guard !raw.isEmpty else {
                throw GoldenCaptureError.invalidPositionSet("empty position set")
            }
            let positions = try raw.split(separator: ",", omittingEmptySubsequences: false).map {
                field -> Int in
                guard !field.isEmpty, let value = Int(field), value >= 0 else {
                    throw GoldenCaptureError.invalidPositionSet(String(field))
                }
                return value
            }
            return try ActivationDumpPositionSet(positions)
        }
        let first = environment["TINYTITAN_ACT_DUMP_FIRST_POSITION"].flatMap(Int.init) ?? 0
        let count = environment["TINYTITAN_ACT_DUMP_POSITIONS"].flatMap(Int.init) ?? 1
        return try ActivationDumpPositionSet(first: first, count: count)
    }

    func contains(_ position: Int) -> Bool { sorted.contains(position) }

    func writeTokens(
        _ tokens: ArraySlice<Int32>, startPosition: Int, root: URL?
    ) throws {
        guard let root else { return }
        for (offset, token) in tokens.enumerated() {
            let position = startPosition + offset
            guard contains(position) else { continue }
            let directory = root.appendingPathComponent("pos\(position)", isDirectory: true)
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            try "\(token)\n".write(
                to: directory.appendingPathComponent("token.txt"),
                atomically: true, encoding: .utf8)
        }
    }
}

struct QSASelectionCapture: Codable, Equatable, Sendable {
    let layer: Int
    let position: Int
    let mask: [UInt8]
    let compactIndices: [UInt32]
    let compactCount: Int
    let scores: [Float]
    let cutMargin: Float?
    let tiedBlocks: [[UInt32]]

    enum CodingKeys: String, CodingKey {
        case layer, position, mask, scores
        case compactIndices = "compact_indices", compactCount = "compact_count"
        case cutMargin = "cut_margin", tiedBlocks = "tied_blocks"
    }
}

struct QSACaptureWriter: Sendable {
    let root: URL

    func write(_ capture: QSASelectionCapture) throws {
        guard capture.layer >= 0, capture.position >= 0,
            capture.compactCount == capture.compactIndices.count,
            capture.compactIndices.allSatisfy({ Int($0) < capture.mask.count }),
            capture.mask.allSatisfy({ $0 == 0 || $0 == 1 })
        else {
            throw GoldenCaptureError.invalidManifest("inconsistent QSA selection capture")
        }
        let directory = root.appendingPathComponent("pos\(capture.position)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(capture)
        try data.write(
            to: directory.appendingPathComponent("qsa_layer\(capture.layer).json"),
            options: .atomic)
    }
}

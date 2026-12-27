import Foundation
import Testing
@testable import TurboFieldfare

/// The research routing trace `Scripts/next-layer-guess/` fits on: off unless
/// the environment names a directory, and one fixed-size record per call in
/// the layout `fit_guess.py` reads.
@Suite struct RoutingTraceWriterTests {
    private static let config = ArchConfig.gemma4_26B_A4B

    @Test func offWithoutTheEnvironmentVariable() throws {
        #expect(try RoutingTraceWriter(environment: [:], config: Self.config) == nil)
        #expect(try RoutingTraceWriter(
            environment: [RoutingTraceWriter.environmentKey: ""], config: Self.config) == nil)
    }

    @Test func writesMetaRouterMatrixAndFixedSizeRecords() throws {
        let cfg = Self.config
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("routing-trace-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let writer = try #require(try RoutingTraceWriter(
            environment: [RoutingTraceWriter.environmentKey: directory.path], config: cfg))

        let D = cfg.hiddenSize, E = cfg.numExperts, K = cfg.topKExperts
        try writer.writeRouterMatrix(layer: 3, [Float](repeating: 0.5, count: E * D))
        let scores = (0..<E).map { Float($0) }
        let input = [UInt16](repeating: 0x3C00, count: D)  // FP16 1.0
        let output = [UInt16](repeating: 0x4000, count: D)  // FP16 2.0
        let experts = Array(0..<K)
        for (layer, misses) in [(0, [2, 5]), (1, nil)] as [(Int, [Int]?)] {
            try scores.withUnsafeBufferPointer { s in
                try input.withUnsafeBytes { i in
                    try output.withUnsafeBytes { o in
                        try writer.append(position: 7, layer: layer, experts: experts,
                                          missedExperts: misses, scores: s.baseAddress!,
                                          routerInput: i.baseAddress!, layerOutput: o.baseAddress!)
                    }
                }
            }
        }
        let recordBytes = writer.recordBytes

        let meta = try JSONSerialization.jsonObject(
            with: Data(contentsOf: directory.appendingPathComponent("meta.json"))) as? [String: Int]
        #expect(meta == ["hiddenSize": D, "numExperts": E, "topK": K,
                         "numLayers": cfg.numLayers, "recordBytes": recordBytes])
        #expect(recordBytes == 4 * (3 + 2 * K) + 4 * E + 4 * D)
        let router = try Data(contentsOf: directory.appendingPathComponent("router_L03.f32"))
        #expect(router.count == 4 * E * D)

        let trace = try Data(contentsOf: directory.appendingPathComponent("trace.bin"))
        #expect(trace.count == 2 * recordBytes)
        func int32(_ record: Int, _ index: Int) -> Int32 {
            trace.withUnsafeBytes {
                Int32(littleEndian: $0.loadUnaligned(
                    fromByteOffset: record * recordBytes + 4 * index, as: Int32.self))
            }
        }
        #expect([int32(0, 0), int32(0, 1), int32(0, 2)] == [7, 0, 2])
        #expect(int32(0, 3 + K) == 2 && int32(0, 4 + K) == 5 && int32(0, 5 + K) == -1)
        #expect(int32(1, 1) == 1 && int32(1, 2) == -1)
    }
}

import Foundation
import Metal
import Testing
import TinyTitanCore
@testable import Qwen38FlashNext

@Suite("Qwen 3.8 model load family gate")
struct ModelLoadFamilyGateTests {
    private func install(family: String) throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen38-load-gate-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        func slot(_ bits: Int) -> [String: Any] {
            [
                "weightBits": bits, "scheme": "affine", "scaleType": "bf16",
                "biasType": "bf16", "groupSize": 64,
            ]
        }
        let manifest: [String: Any] = [
            "magic": "SSDAI", "versionMajor": 1, "versionMinor": 0,
            "flags": [String: Bool](), "modelID": "qwen3.8-flash-next-8bitrest",
            "arch": [
                "hiddenSize": 2560, "ffnIntermediate": 640, "moeIntermediateSize": 640,
                "numHeads": 24, "numKVHeads": 2, "numFullKVHeads": 2,
                "headDim": 256, "fullHeadDim": 256, "vocabSize": 248320,
                "slidingWindow": 0, "finalLogitSoftcap": 0.0,
                "ropeTheta": 10_000_000.0, "fullRopeTheta": 10_000_000.0,
                "partialRotaryFactor": 0.25, "numLayers": 48, "numExperts": 512,
                "topKExperts": 10, "tieWordEmbeddings": false, "attentionKEqV": false,
                "hiddenActivation": "silu",
                "fullAttentionLayerMask": Array(repeating: 1, count: 48), "family": family,
            ],
            "files": [:], "expertsPerLayer": 512, "numLayers": 48, "expertStride": 16384,
            "quant": [
                "embedding": slot(8), "attention": slot(8), "router": slot(8),
                "sharedExpert": slot(8), "routedExpert": slot(4),
            ],
        ]
        try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
            .write(to: root.appendingPathComponent("manifest.json"))
        return root
    }

    @Test func qwen38ReachesIntegrityChecksInsteadOfFailingTheFamilyGate() throws {
        let directory = try install(family: "qwen38flash")
        defer { try? FileManager.default.removeItem(at: directory) }
        let device = try #require(MTLCreateSystemDefaultDevice())
        do {
            _ = try Model.load(
                directoryURL: directory, device: device, expecting: .qwen38FlashNext,
                integrityPolicy: .sizeCheckTrustedReceipt)
            Issue.record("an install without payload or receipt unexpectedly loaded")
        } catch ModelError.trustedReceiptInvalid(let detail) {
            #expect(detail.contains("verified-install.json"))
        } catch {
            Issue.record("Qwen failed before receipt validation: \(error)")
        }
    }

    @Test func unsupportedFamiliesAreStillRejectedBeforeIntegrityChecks() throws {
        let directory = try install(family: "qwen36")
        defer { try? FileManager.default.removeItem(at: directory) }
        let device = try #require(MTLCreateSystemDefaultDevice())
        do {
            _ = try Model.load(
                directoryURL: directory, device: device, expecting: .qwen38FlashNext,
                integrityPolicy: .sizeCheckTrustedReceipt)
            Issue.record("an unsupported family unexpectedly loaded")
        } catch ArchResolutionError.unsupportedFamily(let family) {
            #expect(family == "qwen36")
        } catch {
            Issue.record("unsupported family reached the wrong failure: \(error)")
        }
    }
}

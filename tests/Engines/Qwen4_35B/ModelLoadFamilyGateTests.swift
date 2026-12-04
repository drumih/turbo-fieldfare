import Foundation
import Metal
import Testing
import TinyTitanCore
@testable import Qwen4_35B

@Suite("Qwen 4 35B model load family gate")
struct ModelLoadFamilyGateTests {
    private func install(family: String) throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-35b-load-gate-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        func slot(_ bits: Int) -> [String: Any] {
            [
                "weightBits": bits, "scheme": "affine", "scaleType": "bf16",
                "biasType": "bf16", "groupSize": 64,
            ]
        }
        let manifest: [String: Any] = [
            "magic": "SSDAI", "versionMajor": 1, "versionMinor": 0,
            "flags": [String: Bool](), "modelID": "qwen4-35b-a3b-4e16r",
            "arch": [
                "hiddenSize": 2048, "ffnIntermediate": 512, "moeIntermediateSize": 512,
                "numHeads": 16, "numKVHeads": 2, "numFullKVHeads": 2,
                "headDim": 256, "fullHeadDim": 256, "vocabSize": 248320,
                "slidingWindow": 0, "finalLogitSoftcap": 0.0,
                "ropeTheta": 10_000_000.0, "fullRopeTheta": 10_000_000.0,
                "partialRotaryFactor": 0.25, "numLayers": 40, "numExperts": 256,
                "topKExperts": 8, "tieWordEmbeddings": false, "attentionKEqV": false,
                "hiddenActivation": "silu",
                "fullAttentionLayerMask": Array(repeating: 1, count: 40), "family": family,
            ],
            "files": [:], "expertsPerLayer": 256, "numLayers": 40, "expertStride": 16384,
            "quant": [
                "embedding": slot(8), "attention": slot(8), "router": slot(8),
                "sharedExpert": slot(8), "routedExpert": slot(4),
            ],
        ]
        try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
            .write(to: root.appendingPathComponent("manifest.json"))
        return root
    }

    @Test func qwen4ReachesIntegrityChecksInsteadOfFailingTheFamilyGate() throws {
        let directory = try install(family: "qwen4flash")
        defer { try? FileManager.default.removeItem(at: directory) }
        let device = try #require(MTLCreateSystemDefaultDevice())
        do {
            _ = try Model.load(
                directoryURL: directory, device: device, expecting: .qwen4Flash,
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
                directoryURL: directory, device: device, expecting: .qwen4Flash,
                integrityPolicy: .sizeCheckTrustedReceipt)
            Issue.record("an unsupported family unexpectedly loaded")
        } catch ArchResolutionError.unsupportedFamily(let family) {
            #expect(family == "qwen36")
        } catch {
            Issue.record("unsupported family reached the wrong failure: \(error)")
        }
    }
}

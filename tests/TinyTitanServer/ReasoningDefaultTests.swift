import Foundation
import Testing
import TinyTitanCore
@testable import TinyTitanServerCore
import TinyTitanVariants

/// A model whose card declares thinking as its default (Qwen 4 35B-A3B) gets
/// it only when the operator did not choose a reasoning mode. The choice is
/// made from the install's manifest, before any weights load, because the
/// tokenizer that renders the prompt depends on it.
@Suite("Model-declared thinking default")
struct ReasoningDefaultTests {
    private enum Fixture {
        static func writeQwen4() throws -> URL {
            let root = FileManager.default.temporaryDirectory
                .appendingPathComponent("qwen4-reasoning-\(UUID().uuidString)")
            try FileManager.default.createDirectory(
                at: root, withIntermediateDirectories: true)
            func slot(_ bits: Int) -> [String: Any] {
                [
                    "weightBits": bits, "scheme": "affine", "scaleType": "bf16",
                    "biasType": "bf16", "groupSize": 64,
                ]
            }
            let arch: [String: Any] = [
                "hiddenSize": 2048, "ffnIntermediate": 512, "moeIntermediateSize": 512,
                "numHeads": 16, "numKVHeads": 2, "numFullKVHeads": 2,
                "headDim": 256, "fullHeadDim": 256, "vocabSize": 248_320,
                "slidingWindow": 0, "finalLogitSoftcap": 0.0,
                "ropeTheta": 10_000_000.0, "fullRopeTheta": 10_000_000.0,
                "partialRotaryFactor": 0.25, "numLayers": 40, "numExperts": 256,
                "topKExperts": 8, "tieWordEmbeddings": false, "attentionKEqV": false,
                "hiddenActivation": "silu",
                "fullAttentionLayerMask": Array(repeating: 1, count: 40),
                "family": "qwen4flash",
                "variantGeometry": [
                    "scalars": ["contextLength": 1_048_576.0], "lists": [:],
                ],
            ]
            let manifest: [String: Any] = [
                "magic": "SSDAI", "versionMajor": 1, "versionMinor": 0,
                "flags": [String: Bool](), "modelID": "qwen4-35b-a3b-4e16r",
                "arch": arch, "files": [:], "expertsPerLayer": 256,
                "numLayers": 40, "expertStride": 16384,
                "quant": [
                    "embedding": slot(8), "attention": slot(8), "router": slot(8),
                    "sharedExpert": slot(8), "routedExpert": slot(4),
                ],
            ]
            try JSONSerialization.data(
                withJSONObject: manifest, options: [.sortedKeys]
            ).write(to: root.appendingPathComponent("manifest.json"))
            return root
        }
    }

    private func parsed(_ extra: [String] = []) throws -> (ServerArguments, URL) {
        let install = try Fixture.writeQwen4()
        let arguments = try ServerArguments.parse(["--model", install.path] + extra)
        return (arguments, install)
    }

    @Test func anUnchosenModeTakesTheCardsDefault() throws {
        let (arguments, install) = try parsed()
        #expect(!arguments.reasoningExplicit)
        let reasoning = try arguments.singleModelReasoning(directory: install)
        #expect(reasoning.thinking == .on)
        // Nil lets the plugin's control apply its own default (high), which
        // is what the card publishes; naming one here would bypass it.
        #expect(reasoning.effort == nil)
    }

    @Test func anExplicitOffAlwaysWins() throws {
        let (arguments, install) = try parsed(["--thinking", "off"])
        #expect(arguments.reasoningExplicit)
        let reasoning = try arguments.singleModelReasoning(directory: install)
        #expect(reasoning.thinking == .off)
        #expect(reasoning.effort == nil)
    }

    @Test func anExplicitLevelIsFittedToThePlugin() throws {
        let (arguments, install) = try parsed(["--reasoning", "low"])
        let reasoning = try arguments.singleModelReasoning(directory: install)
        #expect(reasoning.thinking == .on)
        #expect(reasoning.effort == .low)
    }

    @Test func anExplicitEffortAloneIsAlsoAChoice() throws {
        let (arguments, install) = try parsed(["--thinking", "on", "--reasoning-effort", "xhigh"])
        #expect(arguments.reasoningExplicit)
        let reasoning = try arguments.singleModelReasoning(directory: install)
        #expect(reasoning.thinking == .on)
        #expect(reasoning.effort == .xhigh)
    }

    @Test func anEffortAloneSelectsThinkingOnTheCard() throws {
        let (arguments, install) = try parsed(["--reasoning-effort", "xhigh"])
        #expect(arguments.thinkingMode == .on)
        #expect(arguments.reasoningExplicit)
        let reasoning = try arguments.singleModelReasoning(directory: install)
        #expect(reasoning.thinking == .on)
        #expect(reasoning.effort == .xhigh)
    }

    @Test func theInstallDeclaresTheNativeMillionTokenWindow() throws {
        let install = try Fixture.writeQwen4()
        defer { try? FileManager.default.removeItem(at: install) }
        let arguments = try ServerArguments.parse([
            "--model", install.path, "--max-context", "1048576",
        ])
        #expect(arguments.maxContext == 1_048_576)
    }
}

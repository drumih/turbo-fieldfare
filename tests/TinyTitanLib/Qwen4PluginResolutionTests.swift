import Foundation
import Testing
import TinyTitanCore
import TinyTitanPluginAPI
import TinyTitanVariants

@Suite("Qwen 4 35B-A3B plugin resolution")
struct Qwen4PluginResolutionTests {
    private func install(modelID: String, family: String = "qwen4flash", bits: Int = 4) throws
        -> URL
    {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-plugin-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        func slot(_ bits: Int) -> [String: Any] {
            [
                "weightBits": bits, "scheme": "affine", "scaleType": "bf16",
                "biasType": "bf16", "groupSize": 64,
            ]
        }
        let manifest: [String: Any] = [
            "magic": "SSDAI", "versionMajor": 1, "versionMinor": 0,
            "flags": [String: Bool](), "modelID": modelID,
            "arch": [
                "hiddenSize": 2048, "ffnIntermediate": 512, "moeIntermediateSize": 512,
                "numHeads": 16, "numKVHeads": 2, "numFullKVHeads": 2,
                "headDim": 256, "fullHeadDim": 256, "vocabSize": 248320,
                "slidingWindow": 0, "finalLogitSoftcap": 0.0,
                "ropeTheta": 10_000_000.0, "fullRopeTheta": 10_000_000.0,
                "partialRotaryFactor": 0.25, "numLayers": 40, "numExperts": 256,
                "topKExperts": 8, "tieWordEmbeddings": false, "attentionKEqV": false,
                "hiddenActivation": "silu",
                "fullAttentionLayerMask": Array(repeating: 1, count: 40),
                "family": family,
            ],
            "files": [:], "expertsPerLayer": 256, "numLayers": 40,
            "expertStride": 16384,
            "quant": [
                "embedding": slot(8), "attention": slot(8), "router": slot(8),
                "sharedExpert": slot(8), "routedExpert": slot(bits),
            ],
        ]
        try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
            .write(to: root.appendingPathComponent("manifest.json"))
        return root
    }

    @Test func the4E8RInstallResolvesToItsOwnPluginWithoutAFallback() throws {
        let directory = try install(modelID: "qwen4-35b-a3b-4e8r")
        defer { try? FileManager.default.removeItem(at: directory) }
        let resolved = try EngineFactories.pluginRegistry.resolve(directory)
        #expect(resolved.pluginID == "ai.tinytitan.qwen4-35b-a3b-4e8r")
        #expect(resolved.strength == .exact)
        #expect(!resolved.parameters.multiTokenPrediction.accepts(true))
        let identity = try #require(try resolved.modelIdentity())
        #expect(identity.catalogID == "qwen4-35b-a3b_4E8R")
        #expect(identity.displayName == "Qwen 4 35B-A3B 4E-8R")
        #expect(identity.contextLimit == 1_048_576)
        #expect(
            identity.reasoningControl
                == .thinkingWithEffortLevels(
                    defaultEffort: .high, supported: [.low, .high, .xhigh]))
        // The card publishes two rows: instruct is the base and thinking is
        // the twin, with thinking as the declared default.
        #expect(identity.sampling.temperature == 0.7)
        #expect(identity.sampling.topP == 0.80)
        #expect(identity.sampling.presencePenalty == 1.5)
        let thinking = try #require(identity.sampling.thinking)
        #expect(thinking.enabledByDefault)
        #expect(thinking.temperature == 1.0)
        #expect(thinking.topP == 0.95)
        #expect(thinking.presencePenalty == 0)
        // The engine metadata carries the same pair, so the request validator
        // can choose the row from the request's mode without a load.
        let metadata = try resolved.engineFactory().metadata(directory)
        #expect(metadata.sampling == identity.sampling)
    }

    @Test func unsupportedQwen4IdentitiesAndWidthsFail() throws {
        for (modelID, bits) in [
            ("qwen4-35b-a3b-4e8r", 8), ("qwen4-35b-a3b-other", 4),
        ] {
            let directory = try install(modelID: modelID, bits: bits)
            defer { try? FileManager.default.removeItem(at: directory) }
            #expect(throws: PluginRegistryError.noPlugin(directory: directory.path)) {
                try EngineFactories.pluginRegistry.resolve(directory)
            }
        }
    }

    @Test func theQwen38InstallDoesNotResolveToTheQwen4Plugin() throws {
        let directory = try install(modelID: "qwen4-35b-a3b-4e8r", family: "qwen38flash")
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(throws: PluginRegistryError.noPlugin(directory: directory.path)) {
            try EngineFactories.pluginRegistry.resolve(directory)
        }
    }
}

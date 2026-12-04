import Foundation
import Testing
import TinyTitanCore
import TinyTitanPluginAPI
import TinyTitanVariants

@Suite("Qwen 4 35B-A3B plugin resolution")
struct Qwen4PluginResolutionTests {
    /// The dense roles a 4E16R manifest lists in `promoted`: every tensor a slot
    /// describes is stored at the checkpoint's bf16, so the slots keep the
    /// snapshot's base width and the names carry the absence of packing.
    private static let denseRoles = [
        "model.embed_tokens", "lm_head",
        "model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj", "model.layers.0.self_attn.o_proj",
        "model.layers.0.linear_attn.in_proj_qkv",
        "model.layers.0.linear_attn.in_proj_z",
        "model.layers.0.linear_attn.in_proj_a",
        "model.layers.0.linear_attn.in_proj_b",
        "model.layers.0.linear_attn.out_proj", "model.layers.0.mlp.gate",
        "model.layers.0.mlp.shared_expert.gate_proj",
        "model.layers.0.mlp.shared_expert.up_proj",
        "model.layers.0.mlp.shared_expert.down_proj",
    ]

    private func install(
        modelID: String, family: String = "qwen4flash", bits: Int = 4,
        promoted: [String]? = denseRoles
    ) throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-plugin-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        func slot(_ bits: Int) -> [String: Any] {
            [
                "weightBits": bits, "scheme": "affine", "scaleType": "bf16",
                "biasType": "bf16", "groupSize": 64,
            ]
        }
        var quant: [String: Any] = [
            "embedding": slot(bits), "attention": slot(bits), "router": slot(8),
            "sharedExpert": slot(bits), "routedExpert": slot(bits),
        ]
        if let promoted { quant["promoted"] = promoted }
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
            "quant": quant,
        ]
        try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
            .write(to: root.appendingPathComponent("manifest.json"))
        return root
    }

    @Test func the4E16RInstallResolvesToItsOwnPluginWithoutAFallback() throws {
        let directory = try install(modelID: "qwen4-35b-a3b-4e16r")
        defer { try? FileManager.default.removeItem(at: directory) }
        let resolved = try EngineFactories.pluginRegistry.resolve(directory)
        #expect(resolved.pluginID == "ai.tinytitan.qwen4-35b-a3b-4e16r")
        #expect(resolved.strength == .exact)
        #expect(!resolved.parameters.multiTokenPrediction.accepts(true))
        let identity = try #require(try resolved.modelIdentity())
        #expect(identity.catalogID == "qwen4-35b-a3b_4E16R")
        #expect(identity.displayName == "Qwen 4 35B-A3B 4E-16R")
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
            ("qwen4-35b-a3b-4e16r", 8), ("qwen4-35b-a3b-other", 4),
        ] {
            let directory = try install(modelID: modelID, bits: bits)
            defer { try? FileManager.default.removeItem(at: directory) }
            #expect(throws: PluginRegistryError.noPlugin(directory: directory.path)) {
                try EngineFactories.pluginRegistry.resolve(directory)
            }
        }
    }

    /// The superseded 8-bit-rest recipe does not probe as this route: it packs
    /// its dense tensors into the slots instead of naming them in `promoted`.
    @Test func aDenseQuantisedBuildDoesNotResolveToTheBF16Route() throws {
        let directory = try install(
            modelID: "qwen4-35b-a3b-4e16r", bits: 4, promoted: nil)
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(throws: PluginRegistryError.noPlugin(directory: directory.path)) {
            try EngineFactories.pluginRegistry.resolve(directory)
        }
    }

    @Test func theQwen38InstallDoesNotResolveToTheQwen4Plugin() throws {
        let directory = try install(modelID: "qwen4-35b-a3b-4e16r", family: "qwen38flash")
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(throws: PluginRegistryError.noPlugin(directory: directory.path)) {
            try EngineFactories.pluginRegistry.resolve(directory)
        }
    }
}

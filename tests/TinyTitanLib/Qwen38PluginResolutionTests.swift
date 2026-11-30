import Foundation
import Testing
import TinyTitanPluginAPI
import TinyTitanVariants

@Suite("Qwen 3.8 Flash Next plugin resolution")
struct Qwen38PluginResolutionTests {
    private func install(modelID: String, family: String = "qwen38flash", bits: Int = 4) throws
        -> URL
    {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen38-plugin-\(UUID().uuidString)")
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
                "hiddenSize": 2560, "ffnIntermediate": 640, "moeIntermediateSize": 640,
                "numHeads": 24, "numKVHeads": 2, "numFullKVHeads": 2,
                "headDim": 256, "fullHeadDim": 256, "vocabSize": 248320,
                "slidingWindow": 0, "finalLogitSoftcap": 0.0,
                "ropeTheta": 10_000_000.0, "fullRopeTheta": 10_000_000.0,
                "partialRotaryFactor": 0.25, "numLayers": 48, "numExperts": 512,
                "topKExperts": 10, "tieWordEmbeddings": false, "attentionKEqV": false,
                "hiddenActivation": "silu",
                "fullAttentionLayerMask": Array(repeating: 1, count: 48),
                "family": family,
            ],
            "files": [:], "expertsPerLayer": 512, "numLayers": 48,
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

    @Test func the8BitRestInstallResolvesToQwenWithoutAnOrnithFallback() throws {
        let directory = try install(modelID: "qwen3.8-flash-next-8bitrest")
        defer { try? FileManager.default.removeItem(at: directory) }
        let resolved = try EngineFactories.pluginRegistry.resolve(directory)
        #expect(resolved.pluginID == "ai.tinytitan.qwen3.8-flash-next-8bitrest")
        #expect(resolved.strength == .exact)
        #expect(!resolved.parameters.multiTokenPrediction.accepts(true))
    }

    @Test func unsupportedQwenIdentitiesAndWidthsFail() throws {
        for (modelID, bits) in [
            ("qwen3.8-flash-next-8bitrest", 8), ("qwen3.8-flash-next-other", 4),
        ] {
            let directory = try install(modelID: modelID, bits: bits)
            defer { try? FileManager.default.removeItem(at: directory) }
            #expect(throws: PluginRegistryError.noPlugin(directory: directory.path)) {
                try EngineFactories.pluginRegistry.resolve(directory)
            }
        }
    }

    @Test func anotherFamilyDoesNotResolveToQwen() throws {
        let directory = try install(modelID: "qwen3.8-flash-next-8bitrest", family: "qwen4flash")
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(throws: PluginRegistryError.noPlugin(directory: directory.path)) {
            try EngineFactories.pluginRegistry.resolve(directory)
        }
    }
}

import Foundation
import Testing
import TinyTitanCore
import TinyTitanPluginAPI
@testable import Qwen4_35B

@Suite("Qwen 4 35B-A3B architecture")
struct Qwen4ArchitectureTests {
    @Test func publishedGeometryIsThe40LayerHybrid() throws {
        let arch = ArchConfig.qwen4Flash
        #expect(arch.family == "qwen4flash")
        #expect(arch.numLayers == 40)
        #expect(arch.numExperts == 256)
        #expect(arch.topKExperts == 8)
        #expect(arch.hiddenSize == 2048)
        #expect(arch.fullAttentionLayerMask.count == 40)
        #expect(arch.fullAttentionLayerMask.filter { $0 == 1 }.count == 10)
        #expect(arch.fullAttentionLayerMask.filter { $0 == 2 }.count == 30)
        for layer in 0..<40 {
            #expect(arch.layerIsFull(layer) == ((layer + 1) % 4 == 0))
        }
        #expect(arch.linearAttention.numKHeads == 16)
        #expect(arch.linearAttention.numVHeads == 32)
        #expect(arch.hyperConnections.count == 4)
        #expect(arch.hyperConnections.lowRank == 256)
        #expect(arch.sparseIndexer.budget == 2048)
        #expect(arch.ple.vocabSizeBase == 10_000_000)
        #expect(arch.ple.layerIndices == [1])
    }

    @Test func pluginConformsWithoutEnablingMTP() {
        #expect(PluginConformance.checkStatic(Qwen4Flash35BPlugin.self).passed)
        let probe = InstallProbe(
            directory: URL(fileURLWithPath: "/unused"), manifest: nil, declaredFamily: nil)
        #expect(!Qwen4Flash35BPlugin.parameters(for: probe).multiTokenPrediction.accepts(true))
        #expect(Qwen4Flash35BPlugin.pluginID == "ai.tinytitan.qwen4-35b-a3b-4e16r")
    }

    @Test func profileRowCarriesTheCheckpointSampling() {
        let profile = ModelProfile.resolve(
            modelID: "qwen4-35b-a3b-4e16r", family: .qwen4flash, weightBits: 4)
        #expect(profile.isTabled)
        #expect(profile.sampling.temperature == 1.0)
        #expect(profile.sampling.topK == 20)
        #expect(profile.sampling.topP == 0.95)
        let unknown = ModelProfile.resolve(
            modelID: "someone-else", family: .qwen4flash, weightBits: 4)
        #expect(!unknown.isTabled)
    }
}

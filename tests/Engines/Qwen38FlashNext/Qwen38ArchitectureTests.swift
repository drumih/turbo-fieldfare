import Foundation
import Testing
import TinyTitanCore
import TinyTitanPluginAPI
@testable import Qwen38FlashNext

@Suite("Qwen 3.8 Flash Next architecture")
struct Qwen38ArchitectureTests {
    @Test func restoredGeometryIsThe48LayerHybrid() throws {
        let arch = ArchConfig.qwen38FlashNext
        #expect(arch.family == "qwen38flash")
        #expect(arch.numLayers == 48)
        #expect(arch.numExperts == 512)
        #expect(arch.topKExperts == 10)
        #expect(arch.fullAttentionLayerMask.count == 48)
        #expect(arch.fullAttentionLayerMask.filter { $0 == 1 }.count == 12)
        #expect(arch.fullAttentionLayerMask.filter { $0 == 2 }.count == 36)
        for layer in 0..<48 {
            #expect(arch.layerIsFull(layer) == ((layer + 1) % 4 == 0))
        }
        #expect(arch.linearAttention.numKHeads == 16)
        #expect(arch.linearAttention.numVHeads == 48)
        #expect(arch.hyperConnections.count == 4)
    }

    @Test func pluginConformsWithoutEnablingMTP() {
        #expect(PluginConformance.checkStatic(Qwen38FlashNextPlugin.self).passed)
        let probe = InstallProbe(
            directory: URL(fileURLWithPath: "/unused"), manifest: nil, declaredFamily: nil)
        #expect(!Qwen38FlashNextPlugin.parameters(for: probe).multiTokenPrediction.accepts(true))
    }
}

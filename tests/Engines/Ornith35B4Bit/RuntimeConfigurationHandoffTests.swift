import Testing

@testable import Ornith35B4Bit

@Suite struct RuntimeConfigurationHandoffTests {
    @Test func theRunnerReceivesThePlannedExecutionMode() throws {
        let planned = try RuntimeConfiguration(
            forceLogitsHead: true, decodeExpertExecution: .gpuResidency)
        let resolved = try Ornith35B4BitPlugin.runnerRuntime(from: planned)
        #expect(resolved.decodeExpertExecution == .gpuResidency)
    }

    @Test func schedulingHandoffPreservesUnrelatedRunnerDefaults() throws {
        let planned = try RuntimeConfiguration(
            expertCacheSlots: 160,
            prefillChunkTokens: 4_096,
            forceLogitsHead: false,
            decodeExpertExecution: .gpuResidency,
            expertIOSynchronization: .event,
            expertIOSubmission: .immediate,
            expertIOTimeline: .perLayer)
        let resolved = try Ornith35B4BitPlugin.runnerRuntime(from: planned)
        #expect(resolved.decodeExpertExecution == .gpuResidency)
        #expect(resolved.expertIOSynchronization == .event)
        #expect(resolved.expertIOSubmission == .immediate)
        #expect(resolved.expertIOTimeline == .perLayer)
        #expect(resolved.expertCacheSlots == 64)
        #expect(resolved.prefillChunkTokens == 128)
        #expect(resolved.headPath == .logits)
    }
}

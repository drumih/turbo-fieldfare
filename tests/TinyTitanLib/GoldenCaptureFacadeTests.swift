import Testing
import TinyTitanCore
@testable import TinyTitanLib

@Suite struct GoldenCaptureFacadeTests {
    @Test func generatedIDsAndStopReasonReachTheSummary() {
        let completion = ServerCompletion(
            content: "", toolCalls: [], finishReason: "stop",
            usage: OpenAIUsage(promptTokens: 2, completionTokens: 2, totalTokens: 4),
            engineStopReason: .eos, generatedTokenIDs: [42, 151_645])
        let summary = GenerationSummary(completion: completion, cancelled: false)
        #expect(summary.generatedTokenIDs == [42, 151_645])
        #expect(summary.decodeStopReason == .eos)
    }
}

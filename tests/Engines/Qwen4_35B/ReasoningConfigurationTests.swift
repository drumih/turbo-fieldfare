import Foundation
import Testing
import TinyTitanCore
@testable import Qwen4_35B

/// The reasoning and sampling contract the Qwen 4 35B-A3B model card
/// publishes. Pinned here because the engine's copy of the family table is
/// what both the server and the CLI advertise; a level the card does not
/// define would be sent to a template that raises on it (the 3.8 set includes
/// `medium`, which the 4.0 template refuses).
@Suite("Qwen4 reasoning and sampling configuration")
struct Qwen4ReasoningConfigurationTests {
    @Test func theCardLevelsAndDefaultAreDeclaredExactly() {
        let control = ModelFamily.qwen4flash.reasoningControl
        #expect(
            control
                == .thinkingWithEffortLevels(
                    defaultEffort: .high, supported: [.low, .high, .xhigh]))
        #expect(
            ModelFamily.qwen4flash.supportedReasoningLevels
                == [.off, .low, .high, .xhigh])
        // `off` is the thinking switch, not an effort: asking for an effort
        // while it is off is an argument error, not an inert setting.
        #expect(ModelFamily.qwen4flash.supportsThinkingOff)
    }

    @Test func thinkingDefaultsToHighAndIsSilentWhenOff() {
        #expect(
            ModelFamily.qwen4flash.effectiveReasoningEffort(
                thinkingMode: .on, effort: nil) == .high)
        #expect(
            ModelFamily.qwen4flash.effectiveReasoningEffort(
                thinkingMode: .on, effort: .low) == .low)
        #expect(
            ModelFamily.qwen4flash.effectiveReasoningEffort(
                thinkingMode: .off, effort: nil) == nil)
    }

    @Test func theTemplateRejectsMediumButAcceptsEveryAdvertisedLevel() throws {
        #expect(throws: ModelReasoningControlError.self) {
            try ModelFamily.qwen4flash.validateReasoning(
                thinkingMode: .on, effort: .medium)
        }
        for effort in [ModelReasoningEffort.low, .high, .xhigh] {
            try ModelFamily.qwen4flash.validateReasoning(
                thinkingMode: .on, effort: effort)
        }
    }

    @Test func theTwoSamplingRowsAreTheCards() {
        let thinking = GenerationDefaults.qwen4Thinking
        #expect(thinking.temperature == 1.0)
        #expect(thinking.topP == 0.95)
        #expect(thinking.topK == 20)
        #expect(thinking.presencePenalty == 0)
        let instruct = GenerationDefaults.qwen4Instruct
        #expect(instruct.temperature == 0.7)
        #expect(instruct.topP == 0.80)
        #expect(instruct.topK == 20)
        #expect(instruct.presencePenalty == 1.5)
        #expect(GenerationDefaults.forFamily(.qwen4flash, thinking: true) == thinking)
        #expect(GenerationDefaults.forFamily(.qwen4flash, thinking: false) == instruct)
    }

    @Test func theProfileStartsOnTheCardsThinkingRow() {
        let profile = ModelProfile.resolve(
            modelID: "qwen4-35b-a3b-4e16r", family: .qwen4flash, weightBits: 4)
        #expect(profile.isTabled)
        #expect(profile.sampling.temperature == 1.0)
        #expect(profile.sampling.topP == 0.95)
        #expect(profile.sampling.presencePenalty == 0)
    }
}

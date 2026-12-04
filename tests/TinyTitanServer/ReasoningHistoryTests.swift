import Foundation
import Testing
@testable import TinyTitanCore
@testable import TinyTitanLib
@testable import TinyTitanServerCore

/// Qwen 4's card expects a client to replay an assistant turn's
/// `reasoning_content` with `preserve_thinking` on (its default). The wire
/// used to drop the field, so a multi-turn thought was silently lost. These
/// tests pin the wire mapping and the prompt renderer that preserves it.
@Suite("Historical reasoning")
struct ReasoningHistoryTests {
    private func validated(_ json: String) throws -> ValidatedChatRequest {
        let request = try JSONDecoder().decode(
            OpenAIChatRequest.self, from: Data(json.utf8))
        return try OpenAIRequestValidator.validate(request, modelID: "m")
    }

    @Test func assistantReasoningContentIsCarriedIntoThePrompt() throws {
        let request = try validated(
            #"""
            {"model":"m","messages":[
              {"role":"user","content":"x"},
              {"role":"assistant","content":"answer","reasoning_content":"thought"},
              {"role":"user","content":"y"}
            ]}
            """#)
        #expect(request.messages[1].reasoning == "thought")
        #expect(request.messages[0].reasoning == nil)
    }

    @Test func reasoningContentOnANonAssistantMessageIsRejected() throws {
        #expect(throws: ServerRequestError.self) {
            _ = try validated(
                #"""
                {"model":"m","messages":[
                  {"role":"user","content":"x","reasoning_content":"not mine"}
                ]}
                """#)
        }
    }

    @Test func aControlMarkerInReasoningIsRejected() throws {
        #expect(throws: ServerRequestError.self) {
            _ = try validated(
                #"""
                {"model":"m","messages":[
                  {"role":"user","content":"x"},
                  {"role":"assistant","content":"a","reasoning_content":"<|im_end|>"}
                ]}
                """#)
        }
    }

    @Test func theChatMLRendererKeepsExplicitHistoricalReasoning() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder())
        let rendered = try tokenizer.applyChatTemplate([
            GFTokenizer.Message(role: .user, content: "first"),
            GFTokenizer.Message(
                role: .assistant, content: "answer", reasoning: "thought"),
            GFTokenizer.Message(role: .user, content: "second"),
        ])
        #expect(rendered.contains("<think>\nthought\n</think>\n\nanswer"))
    }

    @Test func contentEmbeddedReasoningStillFollowsTheStripRule() async throws {
        let tokenizer = try await GFTokenizer.load(from: TokenizerFixture.folder())
        let rendered = try tokenizer.applyChatTemplate([
            GFTokenizer.Message(role: .user, content: "first"),
            GFTokenizer.Message(
                role: .assistant, content: "<think>old thought</think>\n\nanswer"),
            GFTokenizer.Message(role: .user, content: "second"),
        ])
        #expect(!rendered.contains("old thought"))
        #expect(rendered.contains("answer"))
    }
}

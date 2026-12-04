import Foundation
import Testing
@testable import TinyTitanCore
@testable import TinyTitanLib

@Suite("OpenAI media validation")
struct OpenAIMediaValidationTests {
    /// A 1×1 transparent PNG. The validator only checks the data: URL's shape
    /// and size; the tower decodes the bytes later.
    private static let png =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgwJ/lK3Q6wAAAABJRU5ErkJggg=="

    private func validate(_ json: String) throws -> ValidatedChatRequest {
        let request = try JSONDecoder().decode(
            OpenAIChatRequest.self, from: Data(json.utf8))
        return try OpenAIRequestValidator.validate(request, modelID: "m")
    }

    @Test func anImagePartBecomesAVisionMarkerAndItsBytes() throws {
        let validated = try validate(
            """
            {"model":"m","messages":[{"role":"user","content":[
              {"type":"text","text":"what is this? "},
              {"type":"image_url","image_url":{"url":"data:image/png;base64,\(Self.png)"}}
            ]}]}
            """)
        #expect(validated.images.count == 1)
        #expect(validated.images[0].count > 0)
        let content = try #require(validated.messages.first?.content)
        #expect(content.contains("what is this?"))
        #expect(content.contains("<|vision_start|><|image_pad|><|vision_end|>"))
    }

    @Test func twoImagesKeepTheirOrder() throws {
        let validated = try validate(
            """
            {"model":"m","messages":[{"role":"user","content":[
              {"type":"image_url","image_url":{"url":"data:image/png;base64,\(Self.png)"}},
              {"type":"text","text":" and "},
              {"type":"image_url","image_url":{"url":"data:image/png;base64,\(Self.png)"}}
            ]}]}
            """)
        #expect(validated.images.count == 2)
        let content = try #require(validated.messages.first?.content)
        #expect(
            content
                == "<|vision_start|><|image_pad|><|vision_end|> and <|vision_start|><|image_pad|><|vision_end|>"
        )
    }

    @Test func aRemoteImageURLIsNotFetched() throws {
        #expect(throws: ServerRequestError.self) {
            try validate(
                """
                {"model":"m","messages":[{"role":"user","content":[
                  {"type":"image_url","image_url":{"url":"https://example.com/a.png"}}
                ]}]}
                """)
        }
    }

    @Test func aSystemMessageCannotCarryAnImage() throws {
        #expect(throws: ServerRequestError.self) {
            try validate(
                """
                {"model":"m","messages":[
                  {"role":"system","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,\(Self.png)"}}]},
                  {"role":"user","content":"hi"}
                ]}
                """)
        }
    }

    @Test func aTextPartCannotImpersonateAVisionMarker() throws {
        #expect(throws: ServerRequestError.self) {
            try validate(
                """
                {"model":"m","messages":[{"role":"user","content":[
                  {"type":"text","text":"<|image_pad|>"}
                ]}]}
                """)
        }
    }

    @Test func videoIsRefusedUntilItIsImplemented() throws {
        #expect(throws: ServerRequestError.self) {
            try validate(
                """
                {"model":"m","messages":[{"role":"user","content":[
                  {"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}}
                ]}]}
                """)
        }
    }

    @Test func aTextOnlyRequestHasNoMedia() throws {
        let validated = try validate(
            #"{"model":"m","messages":[{"role":"user","content":"plain"}]}"#)
        #expect(validated.images.isEmpty)
        #expect(validated.videos.isEmpty)
    }
}

import Foundation
import Testing
@testable import TinyTitanCore
@testable import TinyTitanLib
@testable import TinyTitanServerCore

@Suite("Media surface mapping")
struct MediaSurfaceMapperTests {
    private static let png =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgwJ/lK3Q6wAAAABJRU5ErkJggg=="

    @Test func anAnthropicBase64ImageBecomesAChatImagePart() throws {
        let json = """
            {"model":"m","max_tokens":16,"messages":[{"role":"user","content":[
              {"type":"text","text":"what is this?"},
              {"type":"image","source":{"type":"base64","media_type":"image/png","data":"\(Self.png)"}}
            ]}]}
            """
        let request = try JSONDecoder().decode(
            AnthropicMessagesRequest.self, from: Data(json.utf8))
        let chat = try AnthropicMapper.chatRequest(request)
        let validated = try OpenAIRequestValidator.validate(chat, modelID: "m")
        #expect(validated.images.count == 1)
        let message = try #require(validated.messages.first)
        #expect(message.textContent == "what is this?")
        #expect(message.parts == [.text("what is this?"), .image])
    }

    @Test func aResponsesInputImageBecomesAChatImagePart() throws {
        let json = """
            {"model":"m","input":[{"role":"user","content":[
              {"type":"input_text","text":"describe"},
              {"type":"input_image","image_url":"data:image/png;base64,\(Self.png)"}
            ]}]}
            """
        let request = try JSONDecoder().decode(
            ResponsesAPIRequest.self, from: Data(json.utf8))
        let chat = try ResponsesAPIMapper.chatRequest(request)
        let validated = try OpenAIRequestValidator.validate(chat, modelID: "m")
        #expect(validated.images.count == 1)
        let message = try #require(validated.messages.first)
        #expect(message.textContent == "describe")
        #expect(message.parts == [.text("describe"), .image])
    }

    @Test func anAnthropicURLImageIsRefusedByTheValidator() throws {
        let json = """
            {"model":"m","max_tokens":16,"messages":[{"role":"user","content":[
              {"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}
            ]}]}
            """
        let request = try JSONDecoder().decode(
            AnthropicMessagesRequest.self, from: Data(json.utf8))
        let chat = try AnthropicMapper.chatRequest(request)
        #expect(throws: ServerRequestError.self) {
            try OpenAIRequestValidator.validate(chat, modelID: "m")
        }
    }

    @Test func anAssistantImageIsRefused() throws {
        let json = """
            {"model":"m","max_tokens":16,"messages":[{"role":"assistant","content":[
              {"type":"image","source":{"type":"base64","media_type":"image/png","data":"\(Self.png)"}}
            ]}]}
            """
        #expect(throws: ServerRequestError.self) {
            let request = try JSONDecoder().decode(
                AnthropicMessagesRequest.self, from: Data(json.utf8))
            _ = try AnthropicMapper.chatRequest(request)
        }
    }
}

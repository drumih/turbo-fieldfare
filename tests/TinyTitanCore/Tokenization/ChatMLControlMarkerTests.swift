import Foundation
import Testing
@testable import TinyTitanCore

/// Qwen 4's compat tokenizer marks the ChatML control markers as special.
/// The streaming decoder filters a special ID to "", so the tool/think parser
/// would see no markers at all. The reclassification makes exactly those
/// markers literal text while leaving the turn/stop markers special.
@Suite("ChatML control markers")
struct ChatMLControlMarkerTests {
    @Test func qwen4StyleSpecialMarkersBecomeLiteralBarriers() {
        let configuration = GFByteLevelDecoderConfiguration(addedTokens: [
            1: .init(content: "<tool_call>", special: true),
            2: .init(content: "</tool_call>", special: true),
            3: .init(content: "<tool_response>", special: true),
            4: .init(content: "<think>", special: true),
            5: .init(content: "</think>", special: true),
            6: .init(content: "<|im_start|>", special: true),
            7: .init(content: "<|im_end|>", special: true),
        ])
        let fixed = configuration.treatingChatMLControlMarkersAsText()
        for id in [Int32(1), 2, 3, 4, 5] {
            #expect(fixed.addedTokens[id]?.special == false, "id \(id)")
        }
        for id in [Int32(6), 7] {
            #expect(fixed.addedTokens[id]?.special == true, "id \(id)")
        }
    }

    @Test func qwen35LiteralMarkersAreUnchanged() {
        let configuration = GFByteLevelDecoderConfiguration(addedTokens: [
            1: .init(content: "<tool_call>", special: false),
            2: .init(content: "<|im_end|>", special: true),
        ])
        let fixed = configuration.treatingChatMLControlMarkersAsText()
        #expect(fixed.addedTokens[1]?.special == false)
        #expect(fixed.addedTokens[2]?.special == true)
    }

    @Test func theQwen4ToolLoopIdentifierIsRenamedWithoutTouchingProse() throws {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-template-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let template = """
            You may call one or more functions.
            {%- for call in message.get('tool_calls') -%}
              {%- if call is mapping and call.get('id') -%}{{ call.id }}{%- endif -%}
            {%- endfor -%}
            """
        try Data(template.utf8).write(
            to: folder.appendingPathComponent("chat_template.jinja"))
        let patched = try #require(GFTokenizer.toolTemplateOverride(in: folder))
        #expect(patched.contains("for tool_call_item in"))
        #expect(patched.contains("tool_call_item is mapping"))
        #expect(patched.contains("tool_call_item.get("))
        #expect(patched.contains("tool_call_item.id"))
        #expect(patched.contains("You may call one or more functions."))
        #expect(!patched.contains("for call in"))
    }
}

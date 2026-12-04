import Foundation
import Tokenizers

// The prompt renderer: the installed tokenizer's template path and the manual
// ChatML renderer the Qwen families use.
//
// Split out of `Tokenizer.swift` (2026-10-25) as pure code motion under the
// 500-line-per-file rule. `generationSuffix` and `effortSystemInstruction`
// widened from private to internal so the extension can read them.
extension GFTokenizer {
    public func applyChatTemplate(_ messages: [Message]) throws -> String {
        if dialect == .inkling {
            return inklingPromptText(messages: messages, tools: [], structuredAnswer: false)
        }
        return try chatMLChatTemplate(messages)
    }

    /// The message's content with each image part replaced by the Qwen vision
    /// marker, concatenated in wire order as the bundled template's
    /// `render_content` joins them.
    private static func renderedContent(_ message: Message) -> String? {
        guard let parts = message.parts, !parts.isEmpty else { return message.content }
        return parts.map { part in
            switch part {
            case .text(let text): return text
            case .image: return "<|vision_start|><|image_pad|><|vision_end|>"
            case .video: return "<|vision_start|><|video_pad|><|vision_end|>"
            }
        }.joined()
    }

    private func chatMLChatTemplate(_ messages: [Message]) throws -> String {
        var s = ""
        // Effort-aware templates open the conversation with the derived
        // instruction: inside the leading system block when the chat has one,
        // otherwise as a synthetic system block of its own. A leading
        // `developer` message *is* that system block (`Role.templateRole`), so
        // it must not also get a synthetic one in front of it.
        let opensWithGuidance =
            messages.first.map {
                $0.role == .system || $0.role == .developer
            } ?? false
        if let instruction = effortSystemInstruction, !opensWithGuidance {
            s += Self.imStartMark + "system\n" + instruction + Self.imEndMark + "\n"
        }
        // The bundled template's `ns.last_query_index`: the last user turn that
        // is not a `<tool_response>` echo. Everything after it is the turn being
        // *continued* rather than history, which is the distinction the assistant
        // branch below turns on. Default is the final index, so a chat ending on a
        // user turn has nothing after it.
        var lastQueryIndex = messages.count - 1
        for index in stride(from: messages.count - 1, through: 0, by: -1)
        where messages[index].role == .user {
            let trimmed = (messages[index].textContent ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.hasPrefix("<tool_response>"), trimmed.hasSuffix("</tool_response>") {
                continue
            }
            lastQueryIndex = index
            break
        }
        for (index, message) in messages.enumerated() {
            guard let rawContent = Self.renderedContent(message) else {
                throw GFTokenizerError.invalidChatTemplate("messages require content")
            }
            // The bundled Jinja template trims every message's rendered
            // content (`render_content(...)|trim`); the manual renderer
            // mirrors that exactly so both paths agree byte-for-byte.
            var content = rawContent.trimmingCharacters(in: .whitespacesAndNewlines)
            // `developer` is `system` in everything but name here
            // (`Role.templateRole`), so it takes the same place rule and the
            // same effort-instruction fold.
            let isGuidance = message.role == .system || message.role == .developer
            if isGuidance && index != 0 {
                throw GFTokenizerError.invalidChatTemplate("system message must be first")
            }
            if index == 0, isGuidance,
                let instruction = effortSystemInstruction
            {
                content = content.isEmpty ? instruction : instruction + "\n\n" + content
            }
            if message.role == .assistant {
                // Historical assistant turns carry their reasoning *stripped*
                // unless the caller replayed it explicitly: the template takes
                // everything after the last `</think>` as the answer and wraps
                // it back in `<think>…</think>` only when the turn comes after
                // the last real user query (the turn being continued). A
                // caller that sends `reasoning_content` (Qwen 4's card does)
                // has explicitly asked to preserve it, so it is rendered for
                // historical turns too; content-embedded reasoning keeps the
                // template's strip rule.
                let (parsedReasoning, parsedAnswer) = Self.splitThinking(content)
                let explicit = message.reasoning?
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                let reasoning = explicit ?? parsedReasoning
                let answer = explicit == nil ? parsedAnswer : content
                content =
                    index > lastQueryIndex || explicit != nil
                    ? "<think>\n" + reasoning + "\n</think>\n\n" + answer
                    : answer
            }
            s +=
                Self.imStartMark + message.role.templateRole + "\n" + content + Self.imEndMark
                + "\n"
        }
        s += generationSuffix
        return s
    }
}

import Foundation
import Tokenizers

// Tokenizer introspection helpers: the Jinja context, the resolved-special-token
// type, the streaming-decoder check and the special-token resolution.
//
// Split out of `Tokenizer.swift` (2026-09-28) under the 500-line-per-file rule
// (Task 8 of the cleanup runbook) as pure code motion. Four members widened from
// `private` to internal because the initializer that calls them stays in
// Tokenizer.swift: `templateContext`, `ResolvedSpecialTokens`,
// `validateStreamingDecoder` and `resolveChatMLTokens`.
extension GFTokenizer {

    /// The bundled tool template, with a Qwen 4 identifier renamed.
    ///
    /// The reference template uses `{% for call in tool_calls %}`; `call` is
    /// a Jinja reserved word in the Swift parser, which raises "Expected
    /// identifier but found call" only when the macro is rendered. Renaming
    /// the loop variable and its three uses in memory keeps the install and
    /// its receipt untouched.
    static func toolTemplateOverride(in folder: URL) -> String? {
        let url = folder.appendingPathComponent("chat_template.jinja")
        guard
            let data = try? BoundedMetadataRead.read(fileAt: url, maxBytes: 1 << 20),
            let text = String(data: data, encoding: .utf8)
        else { return nil }
        guard text.contains("for call in") else { return text }
        return
            text
            .replacingOccurrences(of: "for call in", with: "for tool_call_item in")
            .replacingOccurrences(of: "call is mapping", with: "tool_call_item is mapping")
            .replacingOccurrences(of: "call.get(", with: "tool_call_item.get(")
            .replacingOccurrences(of: "call.id", with: "tool_call_item.id")
    }

    /// The Jinja context shared by every bundled-template render: the binary
    /// switch always, plus the effort override only when one is active (an
    /// absent key selects the template's own default level).
    static func templateContext(
        thinkingEnabled: Bool,
        reasoningEffort: ModelReasoningEffort?
    ) -> [String: any Sendable] {
        var context: [String: any Sendable] = ["enable_thinking": thinkingEnabled]
        if let reasoningEffort {
            context["reasoning_effort"] = reasoningEffort.rawValue
        }
        return context
    }

    struct ResolvedSpecialTokens {
        let dialect: TokenizerDialect
        let imStartID: Int32
        let bosID: Int32
        let eosID: Int32
        let padID: Int32
        let endOfTurnID: Int32
        let toolCallStartID: Int32
        let toolCallEndID: Int32
        let toolResponseID: Int32
        let toolResponseEndID: Int32
        let channelStartID: Int32
        let channelEndID: Int32
        let thinkStartID: Int32?
        let thinkEndID: Int32?
        let thinkStartMark: String
        let thinkEndMark: String
        let toolCallStartMark: String
        let toolCallEndMark: String
        let stopTokenIDs: Set<Int32>
        let vocabSize: Int
    }

    static func validateStreamingDecoder(
        _ decoder: GFByteLevelDecoderConfiguration,
        tokenizer: any Tokenizer,
        resolved: ResolvedSpecialTokens
    ) throws {
        // Inkling's markers are all special tokens and its decoder reads them
        // by id, never by their text; there is no ChatML barrier to check.
        guard resolved.dialect != .inkling else { return }
        let literalMarkers: [(Int32, String)] = [
            (resolved.toolCallStartID, resolved.toolCallStartMark),
            (resolved.toolCallEndID, resolved.toolCallEndMark),
            (resolved.toolResponseID, "<tool_response>"),
            (resolved.toolResponseEndID, "</tool_response>"),
            (resolved.channelStartID, resolved.thinkStartMark),
            (resolved.channelEndID, resolved.thinkEndMark),
        ]
        for (id, content) in literalMarkers {
            guard let added = decoder.addedTokens[id],
                added.content == content, !added.special
            else {
                throw GFTokenizerError.unsupportedForDialect(
                    "ChatML control token \(content) must be a literal ByteLevel barrier")
            }
        }

        let filteredMarkers = [resolved.eosID, resolved.endOfTurnID]
        for id in filteredMarkers {
            guard decoder.addedTokens[id]?.special == true else {
                let token = tokenizer.convertIdToToken(Int(id)) ?? "id \(id)"
                throw GFTokenizerError.unsupportedForDialect(
                    "ChatML stop token \(token) must be marked special")
            }
        }
    }

    /// Resolves a token string to its ID, rejecting the unk-token fallback
    /// some tokenizers substitute for out-of-vocabulary strings.
    private static func specialTokenID(_ tokenizer: any Tokenizer, _ token: String) -> Int? {
        guard let id = tokenizer.convertTokenToId(token),
            tokenizer.convertIdToToken(id) == token
        else { return nil }
        return id
    }

    /// The model's padded embedding/lm_head row count. The tokenizer's own
    /// vocab (248 077 for Qwen) is smaller; logits buffers and the
    /// embedding/lm_head are sized to the padded rows, and `vocabSize`
    /// reports at least this many.
    private static let paddedLogitsVocabSize = 248_320

    /// Derive the tokenizer's actual vocab by probing `convertIdToToken` for
    /// the first invalid id. Standard vocab files keep ids dense from 0, so
    /// the first nil is the vocab count. Bounded so a pathological tokenizer
    /// cannot make init scan forever; nil means "no reliable derivation".
    private static func derivedVocabSize(_ tokenizer: any Tokenizer) -> Int? {
        // 2,097,152 — far above any shipping vocab.
        let upperBound = 1 << 21
        for id in 0..<upperBound where tokenizer.convertIdToToken(id) == nil {
            return id
        }
        return nil
    }

    /// The tokenizer's control dialect. ChatML is the default; a tokenizer
    /// that spells its markers differently is resolved by its own control
    /// token, and anything else is refused rather than guessed at.
    static func resolveSpecialTokens(
        _ tokenizer: any Tokenizer,
        reasoningEffort: ModelReasoningEffort?
    ) throws -> ResolvedSpecialTokens {
        if let chatML = try? resolveChatMLTokens(tokenizer) { return chatML }
        if specialTokenID(tokenizer, "<|message_model|>") != nil {
            return try resolveInklingTokens(tokenizer)
        }
        throw GFTokenizerError.missingSpecialToken("<|im_start|>")
    }

    /// Inkling 2's dialect (`InklingChatTemplate`). A model turn is a run of
    /// `<|message_model|>` messages closed by `<|content_model_end_sampling|>`,
    /// which is the turn's stop; a turn the model must not write (user, system,
    /// tool) stops it too. Its messages are parsed by id in
    /// `InklingAssistantParser`, so the ChatML-shaped slots carry the nearest
    /// Inkling marker and are read only for diagnostics and the token table.
    ///
    /// `imStartID` is the end-of-text token, which a chat render never holds:
    /// Inkling has no single message-start token, so the prompt cache locates
    /// its messages through `promptMessageMarkers` instead.
    static func resolveInklingTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw GFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        let endOfText = try id("<|endoftext|>")
        let endSampling = try id("<|content_model_end_sampling|>")
        let endMessage = try id("<|end_message|>")
        let invoke = try id("<|content_invoke_tool_json|>")
        let toolTurn = try id("<|message_tool|>")
        let thinking = try id("<|content_thinking|>")
        let foreign = try ["<|message_user|>", "<|message_system|>", "<|message_tool|>"].map(id)
        return ResolvedSpecialTokens(
            dialect: .inkling,
            imStartID: endOfText,
            bosID: endOfText,
            eosID: endOfText,
            padID: endOfText,
            endOfTurnID: endSampling,
            toolCallStartID: invoke,
            toolCallEndID: endMessage,
            toolResponseID: toolTurn,
            toolResponseEndID: endMessage,
            channelStartID: thinking,
            channelEndID: endMessage,
            thinkStartID: nil,
            thinkEndID: nil,
            thinkStartMark: "",
            thinkEndMark: "",
            toolCallStartMark: "",
            toolCallEndMark: "",
            stopTokenIDs: Set([endSampling, endOfText] + foreign),
            // The tokenizer's own count; the logits rows are the model's
            // (`ArchConfig.vocabSize`), which is what the session sizes by.
            vocabSize: Self.derivedVocabSize(tokenizer) ?? 0)
    }

    static func resolveChatMLTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw GFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        // Template rendering recognizes `<|im_start|>` as text; the id is
        // also what interior-checkpoint boundaries are located by.
        let imStart = try id(Self.imStartMark)
        let imEnd = try id(Self.imEndMark)
        let endOfText = try id("<|endoftext|>")
        let toolCallStart = try id("<tool_call>")
        let toolCallEnd = try id("</tool_call>")
        let toolResponse = try id("<tool_response>")
        let toolResponseEnd = try id("</tool_response>")
        let thinkStart = try id("<think>")
        let thinkEnd = try id("</think>")
        return ResolvedSpecialTokens(
            dialect: .chatML,
            imStartID: imStart,
            bosID: endOfText,
            eosID: endOfText,
            padID: endOfText,
            endOfTurnID: imEnd,
            toolCallStartID: toolCallStart,
            toolCallEndID: toolCallEnd,
            toolResponseID: toolResponse,
            toolResponseEndID: toolResponseEnd,
            channelStartID: thinkStart,
            channelEndID: thinkEnd,
            thinkStartID: thinkStart,
            thinkEndID: thinkEnd,
            thinkStartMark: "<think>",
            thinkEndMark: "</think>",
            toolCallStartMark: "<tool_call>",
            toolCallEndMark: "</tool_call>",
            stopTokenIDs: [imEnd, endOfText],
            // At least the model's padded embedding/lm_head rows; larger when
            // the tokenizer's own vocab (derived from `convertIdToToken`)
            // exceeds them.
            vocabSize: max(
                Self.derivedVocabSize(tokenizer) ?? 0,
                Self.paddedLogitsVocabSize))
    }
}

import Foundation
import TinyTitanCore

// The nested input the validator has to walk: a `response_format`, a tool's
// parameter schema and its depth cap, and the message history with its
// tool-call pairing.
//
// Split out of `OpenAIRequestValidator.swift` (2026-10-06) under the
// 500-line-per-file rule as pure code motion. `structuredOutputSchema` was
// already internal, and it kept its own name; the rest of the move is the
// four `private` helpers the cascade in `validate` still calls, and the
// `invalid` constructor they share, became `internal`: `private` is file-scoped
// in Swift, so that is the price of the move. All of it stays module-internal —
// no `public` surface moved, and no behaviour changed.
extension OpenAIRequestValidator {
    /// The compiled schema a `response_format` asks for, or nil for plain text.
    ///
    /// Chat Completions' own spelling is the one parsed. The Responses surface
    /// and the Messages API reshape theirs into it before validation, so the
    /// rule lives in exactly one place: `{"type": "text"}` (the API's own
    /// default) and an unrecognized *shape* stay accepted, a `json_object`
    /// means an object at the top level, and a `json_schema` is compiled by
    /// `JSONSchemaNode` -- which refuses, by name, every keyword a byte-level
    /// grammar cannot promise.
    static func structuredOutputSchema(_ format: JSONValue?) throws -> JSONSchemaNode? {
        guard let format, case .object(let dict) = format,
            case .string(let type)? = dict["type"]
        else {
            return nil
        }
        switch type {
        case "text":
            return nil
        case "json_object":
            return .object(properties: [:], required: [], additional: true)
        case "json_schema":
            guard case .object(let wrapper)? = dict["json_schema"],
                let schema = wrapper["schema"]
            else {
                throw invalid(
                    "json_schema requires json_schema.schema",
                    "response_format.json_schema.schema", "invalid_value")
            }
            do {
                return try JSONSchemaNode.compile(schema)
            } catch let error as JSONSchemaCompileError {
                throw invalid(
                    error.description, "response_format.json_schema.schema",
                    "unsupported_value")
            }
        default:
            throw invalid(
                "response_format \(type) is not supported; use text, json_object or json_schema",
                "response_format", "unsupported_value")
        }
    }

    static func validateTool(_ tool: OpenAITool) throws -> GFTokenizer.FunctionDefinition {
        guard tool.type == "function" else {
            throw invalid("only function tools are supported", "tools", "unsupported_tool")
        }
        let name = tool.function.name
        guard name.range(of: #"^[A-Za-z0-9_-]{1,64}$"#, options: .regularExpression) != nil else {
            throw invalid(
                "tool name must match [A-Za-z0-9_-]{1,64}",
                "tools", "invalid_tool_name")
        }
        guard tool.function.parameters.objectValue != nil else {
            throw invalid(
                "tool parameters must be an object schema",
                "tools", "invalid_tool_schema")
        }
        try validateSchemaKeys(tool.function.parameters)
        let parameters = tool.function.parameters
        guard (try? parameters.jinjaSendableValue()) != nil else {
            throw invalid(
                "tool schema contains a number that cannot be represented exactly",
                "tools", "invalid_tool_schema")
        }
        return GFTokenizer.FunctionDefinition(
            name: name,
            description: tool.function.description ?? "",
            parameters: parameters)
    }

    /// Walk a tool's parameter schema. `depth` bounds the walk: the schema is
    /// network input, and a recursive check with no ceiling of its own is a
    /// check whose limit belongs to whatever parsed the document.
    static func validateSchemaKeys(
        _ schema: JSONValue, depth: Int = 0
    ) throws {
        switch schema {
        case .object(let object):
            try requireSchemaDepth(depth)
            for (schemaKey, value) in object {
                if schemaKey == "properties" {
                    guard case .object(let definitions) = value else {
                        throw invalid(
                            "tool schema properties must be an object",
                            "tools", "invalid_tool_schema")
                    }
                    for (_, definition) in definitions {
                        // ChatML tool-call parameter names are free-form;
                        // only the schema structure itself is validated.
                        try validateSchemaKeys(definition, depth: depth + 1)
                    }
                } else {
                    try validateSchemaKeys(value, depth: depth + 1)
                }
            }
        case .array(let values):
            try requireSchemaDepth(depth)
            for value in values {
                try validateSchemaKeys(value, depth: depth + 1)
            }
        default:
            // Only a container can deepen the walk. Counting a scalar would make
            // this cap mean something other than the same document's schema cap.
            break
        }
    }

    static func requireSchemaDepth(_ depth: Int) throws {
        guard depth <= JSONSchemaNode.maximumNestingDepth else {
            throw invalid(
                "tool schema nests deeper than \(JSONSchemaNode.maximumNestingDepth) levels",
                "tools", "invalid_tool_schema")
        }
    }

    /// Spellings that a chat template turns into a control token.
    ///
    /// A message's content is *text*, but swift-transformers maps an added
    /// token's spelling to its special id before normalisation, so a client
    /// (or a tool result: a fetched page, a file, an MCP result, a memory
    /// recall) could otherwise close its turn and open a `system` one. The
    /// tokenizer records the old assumption as a trusted-input limitation; the
    /// shipped surfaces no longer satisfy it (AUD-0098).
    static let controlMarkers = [
        "<|im_start|>", "<|im_end|>", "<|endoftext|>",
        "<|message_system|>", "<|message_user|>", "<|message_assistant|>",
        "<|message_tool|>", "<|content_text|>", "<|end_message|>",
        "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
        "<|content_image|>", "<|content_video|>", "<|unused_200054|>",
        "<tool_response>", "</tool_response>",
    ]

    /// The largest decoded media payload a request may carry. Images are
    /// re-encoded at model resolution anyway; this bounds the decode before it
    /// allocates.
    static let maximumMediaBytes = 32 * 1024 * 1024
    static let maximumDocumentBytes = 64 * 1024 * 1024

    static let imageDataMIMEs: Set<String> = ["image/png", "image/jpeg", "image/webp"]

    struct ExtractedContent {
        var content: String?
        var parts: [GFTokenizer.ContentPart]
        var images: [Data]
        var videos: [Data]
    }

    /// Decode one `data:` URL's base64 payload. Remote http(s) URLs are not
    /// fetched: the server is loopback and has no policy for outbound requests,
    /// so a client must send the bytes (the OpenAI and Anthropic SDKs base64 an
    /// attached file by default).
    static func decodeDataURL(
        _ url: String, kind: String, mimes: Set<String>,
        limit: Int = maximumMediaBytes
    ) throws -> Data {
        guard url.hasPrefix("data:") else {
            throw invalid(
                "\(kind) input must be a base64 data: URL; remote URLs are not fetched",
                "messages", "invalid_media")
        }
        let rest = url.dropFirst("data:".count)
        guard let comma = rest.firstIndex(of: ",") else {
            throw invalid("\(kind) data: URL has no payload", "messages", "invalid_media")
        }
        let header = rest[..<comma].split(separator: ";")
        guard header.count >= 2, header.last?.lowercased() == "base64" else {
            throw invalid(
                "\(kind) data: URL must be base64-encoded", "messages", "invalid_media")
        }
        let mime = header[0].lowercased()
        guard mimes.contains(mime) else {
            throw invalid(
                "unsupported \(kind) media type \(mime); expected one of \(mimes.sorted().joined(separator: ", "))",
                "messages", "invalid_media")
        }
        let payload = String(rest[rest.index(after: comma)...])
        guard let data = Data(base64Encoded: payload), !data.isEmpty else {
            throw invalid(
                "\(kind) data: URL payload is not valid base64",
                "messages", "invalid_media")
        }
        guard data.count <= limit else {
            throw invalid(
                "\(kind) payload is \(data.count) bytes; the limit is \(limit)",
                "messages", "invalid_media")
        }
        return data
    }

    /// A message's text and its optional `name`: text only, no turn-boundary
    /// marker, and a name shaped like a tool name (it is rendered into the
    /// template's header). Split out of `validateMessages` to keep that
    /// function under the length gate (AUD-0098).
    static func checkedParts(
        _ message: OpenAIChatMessage, role: GFTokenizer.Role
    ) throws -> ExtractedContent {
        if let name = message.name,
            name.range(of: #"^[A-Za-z0-9_-]{1,64}$"#, options: .regularExpression) == nil
        {
            throw invalid(
                "message name must match [A-Za-z0-9_-]{1,64}",
                "messages", "invalid_message")
        }
        guard let content = message.content else {
            return ExtractedContent(content: nil, parts: [], images: [], videos: [])
        }
        var text = ""
        var parts: [GFTokenizer.ContentPart] = []
        let isPartsList: Bool
        if case .parts = content { isPartsList = true } else { isPartsList = false }
        var images: [Data] = []
        var videos: [Data] = []
        for part in content.partsValue() {
            switch part.type {
            case "text":
                guard let value = part.text else {
                    throw invalid(
                        "text content part has no text", "messages", "invalid_message")
                }
                if let marker = controlMarker(in: value) {
                    throw invalid(
                        "message content contains the control marker \(marker)",
                        "messages", "invalid_message")
                }
                text += value
                if isPartsList { parts.append(.text(value)) }
            case "image_url", "input_image":
                guard role != .system, role != .developer else {
                    throw invalid(
                        "system guidance cannot contain images",
                        "messages", "invalid_message")
                }
                guard let url = part.imageURL?.url else {
                    throw invalid(
                        "image content part has no image_url",
                        "messages", "invalid_media")
                }
                images.append(
                    try decodeDataURL(url, kind: "image", mimes: imageDataMIMEs))
                if isPartsList { parts.append(.image) }
            case "file", "input_file":
                guard role != .system, role != .developer else {
                    throw invalid(
                        "system guidance cannot contain documents",
                        "messages", "invalid_message")
                }
                guard part.fileID == nil else {
                    throw ServerRequestError.unsupportedOperation(
                        "file_id input is not supported; send file_data as a base64 data: URL")
                }
                guard let fileData = part.fileData else {
                    throw invalid(
                        "file content part has no file_data", "messages", "invalid_media")
                }
                let pdf = try decodeDataURL(
                    fileData, kind: "PDF", mimes: ["application/pdf"],
                    limit: maximumDocumentBytes)
                let pages: [Data]
                do {
                    pages = try PDFPageRenderer.pageImages(data: pdf)
                } catch {
                    throw invalid(
                        "PDF input: \(error)", "messages", "invalid_media")
                }
                for page in pages {
                    images.append(page)
                    if isPartsList { parts.append(.image) }
                }
            case "video_url", "input_video":
                guard role != .system, role != .developer else {
                    throw invalid(
                        "system guidance cannot contain video",
                        "messages", "invalid_message")
                }
                guard let url = part.videoURL?.url else {
                    throw invalid(
                        "video content part has no video_url",
                        "messages", "invalid_media")
                }
                videos.append(
                    try decodeDataURL(
                        url, kind: "video", mimes: ["video/mp4"],
                        limit: maximumDocumentBytes))
                if isPartsList { parts.append(.video) }
            default:
                throw invalid(
                    "unsupported content part type \(part.type)",
                    "messages", "invalid_message")
            }
        }
        return ExtractedContent(content: text, parts: parts, images: images, videos: videos)
    }

    /// A historical assistant turn's `reasoning_content` is model output the
    /// caller chose to replay (Qwen 4's card). It is only meaningful on an
    /// assistant turn, and it is rendered into the prompt, so a control marker
    /// inside it is refused exactly as one inside `content` is.
    static func validateReasoningContent(
        _ message: OpenAIChatMessage, role: GFTokenizer.Role
    ) throws {
        guard let reasoning = message.reasoningContent else { return }
        guard role == .assistant else {
            throw invalid(
                "reasoning_content is only valid on an assistant message",
                "messages", "invalid_message")
        }
        if let marker = controlMarker(in: reasoning) {
            throw invalid(
                "reasoning_content contains the control marker \(marker)",
                "messages", "invalid_message")
        }
    }

    static func controlMarker(in text: String) -> String? {
        controlMarkers.first { text.contains($0) }
    }

    /// The bundled template refuses a list with no real user turn ("No user
    /// query found in messages"), and a `raise_exception` there escapes the
    /// renderer as HTTP 500. This is the same predicate the renderer means by
    /// `last_query_index`: a `.user` message that is not only a
    /// `<tool_response>` echo (AUD-0099).
    static func hasUserQuery(_ input: [OpenAIChatMessage]) -> Bool {
        input.contains { message in
            guard message.role == GFTokenizer.Role.user.rawValue else { return false }
            let content = (message.content?.partsValue().compactMap(\.text).joined() ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return !(content.hasPrefix("<tool_response>") && content.hasSuffix("</tool_response>"))
        }
    }

    static func validateMessages(
        _ input: [OpenAIChatMessage],
        rules: RequestRules
    ) throws -> (messages: [GFTokenizer.Message], images: [Data], videos: [Data]) {
        guard !input.isEmpty else {
            throw invalid("messages must not be empty", "messages", "invalid_message")
        }
        // The thousand-message ceiling is the wire's; a local caller's history
        // is its own business.
        if rules == .wire {
            guard input.count <= 1000 else {
                throw invalid(
                    "message count exceeds maximum of 1000",
                    "messages", "value_too_large")
            }
        }
        guard hasUserQuery(input) else {
            throw invalid(
                "messages must contain a user turn", "messages", "invalid_message")
        }
        var knownCalls: [String: (name: String, resolved: Bool)] = [:]
        var result: [GFTokenizer.Message] = []
        var images: [Data] = []
        var videos: [Data] = []
        var sawConversationMessage = false
        for message in input {
            guard let role = GFTokenizer.Role(rawValue: message.role) else {
                throw invalid(
                    "unsupported message role \(message.role)",
                    "messages", "invalid_message")
            }
            if role == .system || role == .developer {
                guard !sawConversationMessage else {
                    throw invalid(
                        "system or developer guidance must precede the conversation",
                        "messages", "invalid_message")
                }
            } else {
                sawConversationMessage = true
            }
            let extracted = try Self.checkedParts(message, role: role)
            let content = extracted.content
            let parts = extracted.parts
            images.append(contentsOf: extracted.images)
            videos.append(contentsOf: extracted.videos)
            try Self.validateReasoningContent(message, role: role)
            let calls: [GFTokenizer.HistoricalToolCall] = try (message.toolCalls ?? []).map {
                call in
                guard role == .assistant, call.type == "function",
                    !call.id.isEmpty, knownCalls[call.id] == nil,
                    call.function.name.range(
                        of: #"^[A-Za-z0-9_-]{1,64}$"#,
                        options: .regularExpression) != nil
                else {
                    throw invalid(
                        "invalid or duplicate historical tool call",
                        "messages", "invalid_tool_call")
                }
                if let marker = Self.controlMarker(in: call.function.arguments) {
                    throw invalid(
                        "tool call arguments contain the control marker \(marker)",
                        "messages", "invalid_tool_arguments")
                }
                let data = Data(call.function.arguments.utf8)
                let arguments = try JSONDecoder().decode(JSONValue.self, from: data)
                guard arguments.objectValue != nil else {
                    throw invalid(
                        "historical tool arguments must be a JSON object",
                        "messages", "invalid_tool_arguments")
                }
                guard (try? arguments.jinjaSendableValue()) != nil else {
                    throw invalid(
                        "historical tool arguments cannot be represented exactly",
                        "messages",
                        "invalid_tool_arguments")
                }
                knownCalls[call.id] = (call.function.name, false)
                return GFTokenizer.HistoricalToolCall(
                    id: call.id, name: call.function.name, arguments: arguments)
            }
            if role == .tool {
                guard let id = message.toolCallID,
                    let call = knownCalls[id], !call.resolved
                else {
                    throw invalid(
                        "tool result must reference one unresolved call",
                        "messages", "invalid_tool_result")
                }
                knownCalls[id] = (call.name, true)
                guard content != nil else {
                    throw invalid(
                        "tool result content is required",
                        "messages", "invalid_tool_result")
                }
            } else if content == nil && parts.isEmpty && calls.isEmpty {
                throw invalid(
                    "message content is required",
                    "messages", "invalid_message")
            }
            result.append(
                GFTokenizer.Message(
                    role: role,
                    content: content,
                    parts: parts.isEmpty ? nil : parts,
                    toolCalls: calls,
                    toolCallID: message.toolCallID,
                    name: message.name,
                    reasoning: message.reasoningContent))
        }
        // S19: a conversation that ends with an assistant tool call that is
        // never answered by a tool result would resume from an unanswerable
        // state; reject it instead of generating tool-response markup.
        if knownCalls.contains(where: { !$0.value.resolved }) {
            throw invalid(
                "conversation ends with an unresolved tool call",
                "messages", "invalid_tool_call")
        }
        return (result, images, videos)
    }
}

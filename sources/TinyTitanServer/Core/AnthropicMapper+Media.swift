import Foundation
import TinyTitanCore
import TinyTitanLib

extension AnthropicMapper {
    /// An Anthropic `image` block as the chat wire's `image_url` part. Base64
    /// sources become a `data:` URL, which is the only form the request
    /// validator fetches (remote URLs are not).
    static func imagePart(
        _ dict: [String: JSONValue], param: String
    ) throws -> OpenAITextPart {
        guard case .object(let source)? = dict["source"],
            case .string(let kind)? = source["type"]
        else {
            throw invalid("image block requires a source with a type", param)
        }
        switch kind {
        case "base64":
            guard case .string(let media)? = source["media_type"],
                case .string(let data)? = source["data"]
            else {
                throw invalid("base64 image requires media_type and data", param)
            }
            guard ["image/png", "image/jpeg", "image/webp"].contains(media) else {
                throw invalid("unsupported image media type \(media)", param)
            }
            return OpenAITextPart(
                type: "image_url",
                imageURL: OpenAIImageURL(url: "data:\(media);base64,\(data)"))
        case "url":
            guard case .string(let url)? = source["url"] else {
                throw invalid("url image requires url", param)
            }
            return OpenAITextPart(
                type: "image_url", imageURL: OpenAIImageURL(url: url))
        default:
            throw unsupported("image source type \(kind) is not supported", param)
        }
    }

    /// An Anthropic `document` block as a chat `file` part. Only a base64 PDF
    /// is accepted; the validator renders its pages to images.
    static func documentPart(
        _ dict: [String: JSONValue], param: String
    ) throws -> OpenAITextPart {
        guard case .object(let source)? = dict["source"],
            case .string(let kind)? = source["type"]
        else {
            throw invalid("document block requires a source with a type", param)
        }
        guard kind == "base64" else {
            throw unsupported("document source \(kind) is not supported", param)
        }
        guard case .string(let media)? = source["media_type"],
            media == "application/pdf",
            case .string(let data)? = source["data"]
        else {
            throw invalid("document requires media_type application/pdf and data", param)
        }
        return OpenAITextPart(
            type: "file", fileData: "data:application/pdf;base64,\(data)")
    }

    /// Adjacent text blocks are joined the way the text-only path joined the
    /// whole message, so adding an image does not change the text around it.
    static func mergingText(_ parts: [OpenAITextPart]) -> [OpenAITextPart] {
        var result: [OpenAITextPart] = []
        var pending: [String] = []
        func flush() {
            guard !pending.isEmpty else { return }
            result.append(OpenAITextPart(type: "text", text: pending.joined(separator: "\n")))
            pending = []
        }
        for part in parts {
            if part.type == "text", let text = part.text {
                pending.append(text)
            } else {
                flush()
                result.append(part)
            }
        }
        flush()
        return result
    }
}

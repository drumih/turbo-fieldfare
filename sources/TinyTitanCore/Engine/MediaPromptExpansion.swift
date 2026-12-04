import Foundation

/// Expands a chat render's `<|image_pad|>` placeholders to the token count the
/// vision tower produced, and returns the row blocks the runner injects.
///
/// Kept in Core rather than the server so the arithmetic is testable without a
/// model: the server's only job is to supply the pad id and the encoded images.
public enum MediaPromptExpansion {
    public enum Failure: Error, Equatable, CustomStringConvertible {
        case placeholderMismatch(placeholders: Int, images: Int)
        case hiddenSizeMismatch(Int)
        case emptyImage

        public var description: String {
            switch self {
            case .placeholderMismatch(let placeholders, let images):
                "prompt has \(placeholders) image placeholders but \(images) images"
            case .hiddenSizeMismatch(let width):
                "image rows are \(width)-wide, which is not a positive hidden size"
            case .emptyImage:
                "an image encoded to zero tokens"
            }
        }
    }

    public struct Result: Sendable, Equatable {
        public let ids: [Int32]
        public let media: MediaEmbeddings
    }

    public static func expand(
        ids: [Int32], padID: Int32, encoded: [EncodedMedia]
    ) throws -> Result {
        guard !encoded.isEmpty else {
            return Result(ids: ids, media: MediaEmbeddings(blocks: []))
        }
        for image in encoded {
            guard image.hiddenSize > 0 else {
                throw Failure.hiddenSizeMismatch(image.hiddenSize)
            }
            guard image.tokenCount > 0 else { throw Failure.emptyImage }
        }
        let placeholders = ids.reduce(0) { $0 + (Int($1) == Int(padID) ? 1 : 0) }
        guard placeholders == encoded.count else {
            throw Failure.placeholderMismatch(
                placeholders: placeholders, images: encoded.count)
        }
        var expanded: [Int32] = []
        expanded.reserveCapacity(ids.count + encoded.reduce(0) { $0 + $1.tokenCount })
        var blocks: [MediaEmbeddings.Block] = []
        var imageIndex = 0
        for id in ids {
            guard Int(id) == Int(padID) else {
                expanded.append(id)
                continue
            }
            let image = encoded[imageIndex]
            blocks.append(
                MediaEmbeddings.Block(
                    startPosition: expanded.count,
                    hiddenSize: image.hiddenSize, rows: image.rows))
            expanded.append(contentsOf: Array(repeating: id, count: image.tokenCount))
            imageIndex += 1
        }
        return Result(ids: expanded, media: MediaEmbeddings(blocks: blocks))
    }
}

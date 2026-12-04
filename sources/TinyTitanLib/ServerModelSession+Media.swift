import Foundation
import TinyTitanCore
import Tokenizers

extension ServerModelSession {
    /// Encode this request's images and expand each `<|image_pad|>` marker to
    /// the merged token count the tower produced.
    ///
    /// The chat template already places one vision marker block per image in
    /// message order, so the nth pad marker belongs to the nth decoded image.
    /// The expanded ids keep the pad id repeated: the runner replaces those
    /// rows' embeddings with the tower output, and the model never embeds the
    /// pad token itself.
    func expandMedia(
        promptIDs: [Int32], tokenizer: GFTokenizer, images: [Data]
    ) throws -> (ids: [Int32], media: MediaEmbeddings?) {
        guard !images.isEmpty else { return (promptIDs, nil) }
        guard visionAvailable, let encodeImage else {
            throw ServerRequestError.unsupportedOperation(
                "the served model has no vision install (TT-148)")
        }
        guard let padID = tokenizer.tokenizer.convertTokenToId(imagePadToken) else {
            throw ServerRequestError.invalid(
                message: "the tokenizer has no \(imagePadToken) token",
                param: "messages", code: "invalid_media")
        }
        let encoded = try images.map { try encodeImage($0) }
        do {
            let result = try MediaPromptExpansion.expand(
                ids: promptIDs, padID: Int32(padID), encoded: encoded)
            return (result.ids, result.media)
        } catch {
            throw ServerRequestError.invalid(
                message: String(describing: error),
                param: "messages", code: "invalid_media")
        }
    }
}

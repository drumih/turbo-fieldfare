import Foundation
import Testing
import Tokenizers
@testable import TinyTitanCore

/// Model-gated check of the Inkling image marker against the real tokenizer:
///
///     TINYTITAN_INKLING_TOKENIZER=.build/inkling-tokenizer \
///       swift test --no-parallel --filter InklingVisionMarkerTests
///
/// The install carries the same tokenizer; this only removes the need for the
/// 16.5 GB weights to verify the wire path.
@Suite("Inkling vision markers")
struct InklingVisionMarkerTests {
    private static var folder: URL? {
        ProcessInfo.processInfo.environment["TINYTITAN_INKLING_TOKENIZER"]
            .map { URL(fileURLWithPath: $0) }
    }

    @Test(.enabled(if: folder != nil))
    func theImageBlockTokenizesAsThreeSpecialTokensAndOnePad() async throws {
        let folder = try #require(Self.folder)
        let tokenizer = try await GFTokenizer.load(from: folder)
        let padID = try #require(
            tokenizer.tokenizer.convertTokenToId("<|unused_200054|>"))
        let rendered = InklingChatTemplate.render(
            messages: [
                GFTokenizer.Message(
                    role: .user, content: "look",
                    parts: [.text("look"), .image])
            ],
            tools: [], effort: nil, openTextTurn: false)
        #expect(rendered.contains("<|content_image|><|unused_200054|><|end_message|>"))
        let ids = tokenizer.encode(rendered, addBOS: false)
        #expect(ids.filter { Int($0) == padID }.count == 1)
        #expect(
            tokenizer.decode(ids, skipSpecialTokens: false)
                .contains("<|content_image|><|unused_200054|><|end_message|>"))
    }

    @Test(.enabled(if: folder != nil))
    func theExpansionProducesOneTokenPerMergedPosition() async throws {
        let folder = try #require(Self.folder)
        let tokenizer = try await GFTokenizer.load(from: folder)
        let padID = try #require(
            tokenizer.tokenizer.convertTokenToId("<|unused_200054|>"))
        // A 300×200 image is 5×8 Inkling tokens.
        let encoded = EncodedMedia(
            tokenCount: 40, hiddenSize: 2304,
            rows: [Float](repeating: 0, count: 40 * 2304))
        let result = try MediaPromptExpansion.expand(
            ids: [1, Int32(padID), 2], padID: Int32(padID), encoded: [encoded])
        #expect(result.ids.count == 2 + 40)
        #expect(result.media.blocks.first?.rowCount == 40)
    }
}

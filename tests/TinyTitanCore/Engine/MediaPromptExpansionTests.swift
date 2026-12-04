import Testing
@testable import TinyTitanCore

@Suite("Media prompt expansion")
struct MediaPromptExpansionTests {
    private func image(tokens: Int = 3, hidden: Int = 2) -> EncodedMedia {
        EncodedMedia(
            tokenCount: tokens, hiddenSize: hidden,
            rows: (0..<(tokens * hidden)).map(Float.init))
    }

    @Test func onePlaceholderExpandsToTheTowerTokenCount() throws {
        let result = try MediaPromptExpansion.expand(
            ids: [1, 9, 2], padID: 9, encoded: [image(tokens: 3)])
        #expect(result.ids == [1, 9, 9, 9, 2])
        #expect(result.media.blocks.count == 1)
        #expect(result.media.blocks[0].startPosition == 1)
        #expect(result.media.blocks[0].rowCount == 3)
        #expect(result.media.blocks[0].hiddenSize == 2)
    }

    @Test func twoImagesExpandInOrder() throws {
        let result = try MediaPromptExpansion.expand(
            ids: [9, 1, 9], padID: 9,
            encoded: [image(tokens: 2), image(tokens: 4)])
        #expect(result.ids == [9, 9, 1, 9, 9, 9, 9])
        #expect(result.media.blocks.map(\.startPosition) == [0, 3])
        #expect(result.media.blocks.map(\.rowCount) == [2, 4])
    }

    @Test func aMissingImageIsRefused() {
        #expect(throws: MediaPromptExpansion.Failure.self) {
            try MediaPromptExpansion.expand(
                ids: [9, 9], padID: 9, encoded: [image()])
        }
    }

    @Test func anExtraImageIsRefused() {
        #expect(throws: MediaPromptExpansion.Failure.self) {
            try MediaPromptExpansion.expand(
                ids: [9], padID: 9, encoded: [image(), image()])
        }
    }

    @Test func anImageThatEncodedToNothingIsRefused() {
        #expect(throws: MediaPromptExpansion.Failure.emptyImage) {
            try MediaPromptExpansion.expand(
                ids: [9], padID: 9, encoded: [image(tokens: 0)])
        }
    }

    @Test func noImagesLeavesThePromptUntouched() throws {
        let result = try MediaPromptExpansion.expand(
            ids: [1, 2, 3], padID: 9, encoded: [])
        #expect(result.ids == [1, 2, 3])
        #expect(result.media.blocks.isEmpty)
    }
}

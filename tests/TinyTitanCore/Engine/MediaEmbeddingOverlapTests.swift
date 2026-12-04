import Testing
@testable import TinyTitanCore

@Suite("Media embeddings")
struct MediaEmbeddingOverlapTests {
    private func block() -> MediaEmbeddings.Block {
        // Three rows of width 2, occupying prompt positions 10, 11 and 12.
        MediaEmbeddings.Block(
            startPosition: 10, hiddenSize: 2,
            rows: [0, 1, 2, 3, 4, 5])
    }

    @Test func rowsCountFromTheStartPosition() {
        let media = block()
        #expect(media.rowCount == 3)
        #expect(media.rows[media.rowCount * media.hiddenSize - 1] == 5)
    }

    @Test func aChunkBeginningBeforeAndEndingInsideTakesTheWholeRun() {
        let slice = block().overlap(chunkStart: 8, tokenCount: 6)
        #expect(slice?.destinationRow == 2)
        #expect(slice?.sourceRow == 0)
        #expect(slice?.count == 3)
    }

    @Test func aChunkBeginningInsideTakesTheRemainder() {
        let slice = block().overlap(chunkStart: 12, tokenCount: 4)
        #expect(slice?.destinationRow == 0)
        #expect(slice?.sourceRow == 2)
        #expect(slice?.count == 1)
    }

    @Test func aChunkEndingAtTheRunStartDoesNotIntersect() {
        #expect(block().overlap(chunkStart: 0, tokenCount: 10)?.count == nil)
    }

    @Test func aChunkAfterTheRunDoesNotIntersect() {
        #expect(block().overlap(chunkStart: 13, tokenCount: 2)?.count == nil)
    }

    @Test func aChunkWhollyInsideTheRunIsRelativeToBoth() {
        let slice = block().overlap(chunkStart: 11, tokenCount: 1)
        #expect(slice?.destinationRow == 0)
        #expect(slice?.sourceRow == 1)
        #expect(slice?.count == 1)
    }

    @Test func theRequestConfigurationCarriesTheBlocksWithoutChangingTheChunk() {
        let base = PrefillRuntimeConfig.production(chunkTokens: 2_048)
        let media = MediaEmbeddings(block: block())
        let configured = base.withMediaEmbeddings(media)
        #expect(configured.chunkTokens == 2_048)
        #expect(configured.mode == .chunked)
        #expect(configured.mediaEmbeddings?.blocks.count == 1)
        #expect(configured.withMediaEmbeddings(nil).mediaEmbeddings == nil)
    }
}

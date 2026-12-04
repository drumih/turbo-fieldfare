import Foundation

/// The chunked-prefill value vocabulary, promoted from the 6.x runtime
/// (whose shipped variant carried a byte-identical copy). The internal
/// planning helpers became `package` so the engine modules keep using them;
/// nothing else about the types changed.

public enum PrefillError: Error, CustomStringConvertible, Equatable {
    public static let chunkedRequiresChunkedRunnerReason =
        "chunked prefill requires a ChunkedPrefillRunner-backed runtime"

    case chunkedUnsupported(String)
    case chunkedRunnerDirty(String)
    case prefillCursorMismatch(String)
    case unsupportedPrefillSeed(String)

    public var description: String {
        switch self {
        case .chunkedUnsupported(let reason),
            .chunkedRunnerDirty(let reason),
            .prefillCursorMismatch(let reason),
            .unsupportedPrefillSeed(let reason):
            return reason
        }
    }
}

package struct PrefillChunkCommitState: Sendable, Equatable {
    private(set) var isDirty = false
    private(set) var inFlightStartPosition: Int?
    private(set) var inFlightTokenCount: Int?

    var inFlightEndPosition: Int? {
        guard let start = inFlightStartPosition,
            let count = inFlightTokenCount
        else { return nil }
        return start + count
    }

    package init() {}

    package mutating func markDirty(startPosition: Int, tokenCount: Int) {
        precondition(startPosition >= 0, "prefill dirty startPosition must be non-negative")
        precondition(tokenCount > 0, "prefill dirty tokenCount must be positive")
        isDirty = true
        inFlightStartPosition = startPosition
        inFlightTokenCount = tokenCount
    }

    package mutating func markCommitted() {
        isDirty = false
        inFlightStartPosition = nil
        inFlightTokenCount = nil
    }

    package mutating func reset() {
        markCommitted()
    }

    package func requireClean(operation: String) throws {
        guard !isDirty else {
            let range: String
            if let start = inFlightStartPosition, let end = inFlightEndPosition {
                range = " for in-flight chunk [\(start), \(end))"
            } else {
                range = ""
            }
            throw PrefillError.chunkedRunnerDirty(
                "\(operation) rejected because a previous chunked prefill wrote KV rows\(range) but did not commit; call reset() before reusing the runner"
            )
        }
    }
}

package struct PrefillChunkSpan: Sendable, Equatable {
    package let tokenOffset: Int
    package let tokenCount: Int
    package let startPosition: Int
    package let completedCount: Int
}

package enum PrefillChunkPlanner {
    package static func spans(
        tokenCount: Int,
        startPosition: Int,
        config: PrefillRuntimeConfig
    ) -> [PrefillChunkSpan] {
        spans(
            tokenCount: tokenCount,
            startPosition: startPosition,
            chunkTokens: config.chunkTokens)
    }

    package static func spans(
        tokenCount: Int,
        startPosition: Int,
        chunkTokens: Int
    ) -> [PrefillChunkSpan] {
        precondition(tokenCount >= 0, "prefill tokenCount must be non-negative")
        precondition(startPosition >= 0, "prefill startPosition must be non-negative")
        let chunk = max(1, min(chunkTokens, PrefillRuntimeConfig.maxChunkTokens))
        guard tokenCount > 0 else { return [] }

        var spans: [PrefillChunkSpan] = []
        spans.reserveCapacity((tokenCount + chunk - 1) / chunk)
        var offset = 0
        while offset < tokenCount {
            let count = min(chunk, tokenCount - offset)
            let completed = offset + count
            spans.append(
                PrefillChunkSpan(
                    tokenOffset: offset,
                    tokenCount: count,
                    startPosition: startPosition + offset,
                    completedCount: completed))
            offset = completed
        }
        return spans
    }
}

/// Projected media rows to write over the token embeddings of one prompt.
///
/// The rows are the vision tower's output, already merged and projected to the
/// text hidden width, in prompt order. `startPosition` is the absolute prompt
/// position of the first row: the image-pad tokens occupy exactly
/// `rowCount` consecutive positions. A chunk intersects this range and the
/// runner blits the intersection over its embedding rows, so a chunked prefill
/// never needs the whole matrix at once.
///
/// Media rows are inserted *after* the token-embedding lookup and are not
/// multiplied by `embeddingScaledBySqrtHidden`: that scale belongs to the
/// vocabulary embedding, and the reference model merges image features into
/// `inputs_embeds` after the lookup.
/// What a plugin's vision encoder returns for one image: the number of text
/// positions its padded placeholder must expand to, and the projected rows.
public struct EncodedMedia: Sendable, Equatable {
    public let tokenCount: Int
    public let hiddenSize: Int
    public let rows: [Float]

    public init(tokenCount: Int, hiddenSize: Int, rows: [Float]) {
        precondition(tokenCount >= 0, "media token count must be non-negative")
        precondition(hiddenSize >= 0, "media hidden size must be non-negative")
        precondition(
            hiddenSize == 0 || rows.count == tokenCount * hiddenSize,
            "media rows must be tokenCount hidden vectors")
        self.tokenCount = tokenCount
        self.hiddenSize = hiddenSize
        self.rows = rows
    }
}

/// What a plugin's video encoder returns: the tower rows for every temporal
/// group (each group is `temporal_patch_size` frames), split per group so the
/// prompt's timestamped marker blocks can place them.
public struct EncodedVideo: Sendable, Equatable {
    public let frameTokenCount: Int
    public let groupCount: Int
    public let hiddenSize: Int
    /// Row-major `groupCount * frameTokenCount * hiddenSize` float32 values.
    public let rows: [Float]
    /// One timestamp per group, in seconds.
    public let timestamps: [Double]

    public init(
        frameTokenCount: Int, groupCount: Int, hiddenSize: Int,
        rows: [Float], timestamps: [Double]
    ) {
        precondition(frameTokenCount > 0, "a video group needs at least one token")
        precondition(groupCount > 0, "a video needs at least one group")
        precondition(
            rows.count == groupCount * frameTokenCount * hiddenSize,
            "video rows must be groupCount × frameTokenCount × hiddenSize")
        precondition(
            timestamps.count == groupCount, "one timestamp per video group")
        self.frameTokenCount = frameTokenCount
        self.groupCount = groupCount
        self.hiddenSize = hiddenSize
        self.rows = rows
        self.timestamps = timestamps
    }
}

public struct MediaEmbeddings: Sendable, Equatable {
    /// One image's or video's projected rows, occupying consecutive prompt
    /// positions starting at `startPosition`.
    public struct Block: Sendable, Equatable {
        public let startPosition: Int
        public let hiddenSize: Int
        /// Row-major, `rowCount * hiddenSize` float32 values.
        public let rows: [Float]

        public var rowCount: Int {
            hiddenSize > 0 ? rows.count / hiddenSize : 0
        }

        public init(startPosition: Int, hiddenSize: Int, rows: [Float]) {
            precondition(startPosition >= 0, "media start position must be non-negative")
            precondition(hiddenSize >= 0, "media hidden size must be non-negative")
            precondition(
                hiddenSize == 0 || rows.count % hiddenSize == 0,
                "media rows must be a whole number of hidden vectors")
            self.startPosition = startPosition
            self.hiddenSize = hiddenSize
            self.rows = rows
        }

        /// The slice that falls inside `[chunkStart, chunkStart + tokenCount)`,
        /// as a destination row in the chunk, a source row in `rows`, and a
        /// count. Nil when they do not intersect.
        public func overlap(
            chunkStart: Int, tokenCount: Int
        ) -> (destinationRow: Int, sourceRow: Int, count: Int)? {
            let chunkEnd = chunkStart + tokenCount
            let start = max(startPosition, chunkStart)
            let end = min(startPosition + rowCount, chunkEnd)
            guard start < end else { return nil }
            return (start - chunkStart, start - startPosition, end - start)
        }
    }

    public let blocks: [Block]

    public init(blocks: [Block]) {
        self.blocks = blocks
    }

    public init(block: Block) {
        self.blocks = [block]
    }

    public var isEmpty: Bool { blocks.isEmpty }
}

public struct PrefillRuntimeConfig: Sendable, Equatable {
    public enum Mode: String, Sendable, Equatable {
        case off
        case chunked
    }

    /// Larger chunks reduce the number of routed-expert file sweeps during
    /// long prompt prefill. Scratch and KV-ring allocations are sized from the
    /// configured chunk, so the larger ceiling does not change memory use for
    /// callers that retain a smaller setting.
    public static let maxChunkTokens = 4_096

    /// The chunk sizes a production configuration may take. The canonical
    /// copy lives here so the runtime's `RuntimeConfiguration` row and every
    /// variant validate against one list instead of three that can drift.
    public static let allowedProductionChunkTokens: [Int] = [
        32, 64, 128, 256, 512, 1_024, 2_048, 4_096,
    ]

    public let mode: Mode
    public let chunkTokens: Int
    /// Media rows for this request, or nil for a text-only prompt.
    public let mediaEmbeddings: MediaEmbeddings?

    private init(
        mode: Mode, chunkTokens: Int,
        mediaEmbeddings: MediaEmbeddings? = nil
    ) {
        self.mode = mode
        self.chunkTokens = chunkTokens
        self.mediaEmbeddings = mediaEmbeddings
    }

    /// This configuration with the request's media rows attached. The chunk
    /// size and mode are unchanged, so the planner and the scratch sizing do
    /// not need to know a media request exists.
    public func withMediaEmbeddings(_ media: MediaEmbeddings?) -> PrefillRuntimeConfig {
        PrefillRuntimeConfig(
            mode: mode, chunkTokens: chunkTokens, mediaEmbeddings: media)
    }

    public var enabled: Bool { mode == .chunked }

    public static var off: PrefillRuntimeConfig {
        PrefillRuntimeConfig(mode: .off, chunkTokens: 128)
    }

    public static var defaultChunked: PrefillRuntimeConfig {
        production(chunkTokens: 128)
    }

    /// A chunk size chosen by the KV tier rather than the CLI's allowed list.
    /// Host-KV streaming caps the chunk at `windowTokens / selectionWidth`, a
    /// value the user never types and the production factory would reject.
    package static func hostKVChunked(chunkTokens: Int) -> PrefillRuntimeConfig {
        precondition(chunkTokens > 0 && chunkTokens <= maxChunkTokens)
        return PrefillRuntimeConfig(mode: .chunked, chunkTokens: chunkTokens)
    }

    public static func production(chunkTokens: Int) -> PrefillRuntimeConfig {
        precondition(
            allowedProductionChunkTokens.contains(chunkTokens),
            "unsupported prefill chunk size")
        return PrefillRuntimeConfig(mode: .chunked, chunkTokens: chunkTokens)
    }
}

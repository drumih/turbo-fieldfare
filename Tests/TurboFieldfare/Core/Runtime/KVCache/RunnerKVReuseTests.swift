import Foundation
import Testing
@testable import TurboFieldfare

/// What the runner itself settles before its KV is saved, restored or rewound.
/// The toy model stands in for the real one.
@Suite(.serialized) struct RunnerKVReuseTests {
    private static func makeRunner(
        prefetch: Bool = false
    ) throws -> (runner: RealForwardRunner, model: Model) {
        let context = try MetalContext()
        let model = try Model.load(directoryURL: ModelLoaderTests.writeToySynthetic(),
                                   device: context.device, expecting: .gemma4Toy(),
                                   streamingMode: .pread(slotCount: 16))
        let runner = try RealForwardRunner(
            model: model, context: context, maxContext: 64,
            runtimeConfiguration: RuntimeConfiguration(
                earlyExpertRead: prefetch ? .router : .off))
        let kv = try #require(runner.kv)
        kv.advance()
        kv.advance()
        return (runner, model)
    }

    private static func leaveAFailedRead(in runner: RealForwardRunner, model: Model) throws {
        let reads = try #require(runner.earlyExpertReads)
        try reads.issue(layer: 0, experts: [100_000],
                        streamer: model.routedExpertStreamer(layer: 0))
    }

    private static let deadline = ContinuousClock.now + .seconds(600)

    @Test func aFailedEarlyReadStopsARestoreAndLeavesAnEmptyKV() throws {
        let (runner, model) = try Self.makeRunner(prefetch: true)
        let file = try KVPrefixSnapshotFile.create(in: FileManager.default.temporaryDirectory)
        let receipt = try runner.saveKVPrefix(to: file, deadline: Self.deadline)

        try Self.leaveAFailedRead(in: runner, model: model)
        #expect(throws: StreamerError.self) {
            try runner.restoreKVPrefix(receipt, from: file) {}
        }
        #expect(runner.continuationPosition == 0)

        try runner.restoreKVPrefix(receipt, from: file) {}
        #expect(runner.continuationPosition == 2)
    }

    @Test func aFailedEarlyReadStopsASaveAndTheNextOneWorks() throws {
        let (runner, model) = try Self.makeRunner(prefetch: true)
        let file = try KVPrefixSnapshotFile.create(in: FileManager.default.temporaryDirectory)
        try Self.leaveAFailedRead(in: runner, model: model)
        #expect(throws: StreamerError.self) {
            try runner.saveKVPrefix(to: file, deadline: Self.deadline)
        }
        #expect(runner.continuationPosition == 2)
        _ = try runner.saveKVPrefix(to: file, deadline: Self.deadline)
    }

    /// A failed chunk's rows replaced older ones in the ring, so the rewind has
    /// to be measured from the end of that chunk and not from the cursor.
    @Test func aRewindAfterAFailedChunkIsMeasuredFromThatChunksEnd() throws {
        let runner = try Self.makeRunner().runner
        runner.prefillChunkState.markDirty(startPosition: 2, tokenCount: 2)
        // Refused for being past the cursor; the message carries the figure.
        #expect { try runner.rewind(to: 3) } throws: { "\($0)".contains("high water 4") }
    }
}

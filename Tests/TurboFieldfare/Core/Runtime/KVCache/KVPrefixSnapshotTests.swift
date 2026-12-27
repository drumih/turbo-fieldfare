import Darwin
import Foundation
import Metal
import Synchronization
import Testing
@testable import TurboFieldfare

@Suite struct KVPrefixSnapshotTests {
    private let config = ArchConfig.gemma4_26B_A4B
    private static let far = ContinuousClock.now + .seconds(600)

    /// Window 64 in an 80-row ring, so wrapping needs few rows and little RAM.
    private func makeKV(ring: Bool = true, maxContext: Int = 512, capacity: Int = 80) throws -> KVCacheManager {
        try KVCacheManager(device: MetalContext().device, config: config, maxContext: maxContext,
                           fp16RingEnabled: ring, slidingWindow: 64,
                           fp16RingCapacityOverride: ring ? capacity : nil)
    }

    /// Every byte of a row is derived from seed, layer, plane and position.
    private func row(_ kv: KVCacheManager, _ layer: Int, _ position: Int, key: Bool) -> UnsafeMutableRawBufferPointer {
        let slot = key ? kv.kSlot(layer: layer, position: position) : kv.vSlot(layer: layer, position: position)
        return .init(start: slot.buffer.contents() + slot.offset, count: kv.stride(layer: layer))
    }

    private func pattern(_ seed: Int, _ layer: Int, _ position: Int, key: Bool) -> UInt8 {
        UInt8(truncatingIfNeeded: seed &* 31 &+ layer &* 7 &+ position &* 13 &+ (key ? 1 : 100))
    }

    private func fill(_ kv: KVCacheManager, _ range: Range<Int>, seed: Int) {
        for position in range {
            for layer in 0..<config.numLayers {
                for key in [true, false] {
                    memset(row(kv, layer, position, key: key).baseAddress!,
                           Int32(pattern(seed, layer, position, key: key)), kv.stride(layer: layer))
                }
            }
            kv.advance()
        }
    }

    private func mismatches(_ kv: KVCacheManager, position: Int, seed: Int) -> Int {
        var count = 0
        for layer in 0..<config.numLayers {
            let first = kv.layerKind(layer) == .swa ? max(0, position - 64) : 0
            for row in first..<position {
                for key in [true, false] {
                    let expected = pattern(seed, layer, row, key: key)
                    if self.row(kv, layer, row, key: key).contains(where: { $0 != expected }) { count += 1 }
                }
            }
        }
        return count
    }

    private func withDirectory(_ body: (URL) throws -> Void) throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("kv-prefix-tests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        try body(directory)
    }

    @Test(arguments: [1, 1_023, 1_024, 1_025, 1_303, 1_304, 1_305, 2_608, 4_000])
    func layoutCoversTheWindowAndEveryFullRowInWholePages(position: Int) throws {
        let geometry = KVPrefixGeometry(slidingWindowTokens: 1_024, capacityTokens: [1_304, 8_192],
                                        strides: [4_096, 2_048], isSliding: [true, false])
        let layout = try KVPrefixLayout(position: position, geometry: geometry)
        for (layer, first) in [(0, max(0, position - 1_024)), (1, 0)] {
            let stride = geometry.strides[layer]
            let expected = Set((first..<position).map { $0 % geometry.capacityTokens[layer] })
            for plane in KVPrefixPlane.allCases {
                let regions = layout.regions.filter { $0.layer == layer && $0.plane == plane }
                let rows = regions.flatMap { ($0.bufferOffset / stride)..<(($0.bufferOffset + $0.byteCount) / stride) }
                #expect(Set(rows).isSuperset(of: expected))
                #expect(Set(rows).count == rows.count)
                #expect(rows.count < expected.count + 3 * 16_384 / stride)
                #expect(regions.allSatisfy { $0.bufferOffset % 16_384 == 0 && $0.byteCount % 16_384 == 0 })
            }
        }
        var next = 0
        for region in layout.regions {
            #expect(region.fileOffset == next)
            next += region.byteCount
        }
        #expect(layout.byteCount == next)
    }

    @Test func productionPrefixSizeMatchesTheDocumentedFormula() throws {
        let kv = try KVCacheManager(device: MetalContext().device, config: config, maxContext: 16_384,
                                    fp16RingEnabled: true, maxPrefillChunkTokens: 280)
        #expect(try KVPrefixLayout(position: 10_752, geometry: kv.prefixGeometry).byteCount
            == 209_715_200 + 20_480 * 10_752)
    }

    /// Unaligned file or buffer offsets make uncached I/O about half as fast.
    @Test(arguments: [128, 131])
    func everyTransferIsPageAlignedInTheProductionLayout(step: Int) throws {
        let kv = try KVCacheManager(device: MetalContext().device, config: config, maxContext: 16_384,
                                    fp16RingEnabled: true,
                                    maxPrefillChunkTokens: VisionConfig().maximumPooledTokens)
        for position in stride(from: 1_024, through: 16_384, by: step) {
            let layout = try KVPrefixLayout(position: position, geometry: kv.prefixGeometry)
            #expect(layout.regions.allSatisfy {
                [$0.bufferOffset, $0.fileOffset, $0.byteCount].allSatisfy { $0 % 16_384 == 0 }
            })
        }
    }

    @Test func positionsOutsideTheCacheAreRefused() throws {
        let geometry = try makeKV().prefixGeometry
        for position in [-1, 0, 513] {
            #expect(throws: KVPrefixSnapshotError.invalidPosition(position)) {
                try KVPrefixLayout(position: position, geometry: geometry)
            }
        }
    }

    /// The ring has wrapped, a longer continuation and then another conversation
    /// have overwritten everything: exactly the case `rewind` cannot serve.
    @Test(arguments: [1, 63, 64, 65, 80, 81, 200], [true, false])
    func saveThenRestoreIsByteExactAfterOverwrites(position: Int, ring: Bool) throws {
        let kv = try makeKV(ring: ring)
        fill(kv, 0..<position, seed: 1)
        let file = try KVPrefixSnapshotFile.create(in: FileManager.default.temporaryDirectory)
        let receipt = try kv.savePrefix(to: file, deadline: Self.far)
        #expect(mismatches(kv, position: position, seed: 1) == 0)

        fill(kv, position..<(position + 100), seed: 2)
        kv.reset()
        fill(kv, 0..<300, seed: 3)

        for _ in 0..<2 {
            try kv.restorePrefix(receipt, from: file)
            #expect(kv.position == position)
            #expect(kv.highWaterPosition == position)
            #expect(mismatches(kv, position: position, seed: 1) == 0)
            fill(kv, position..<(position + 90), seed: 4)
        }
    }

    /// The window is all that comes back. A rewind below the restored position
    /// needs older sliding rows, and the depth check alone allowed it.
    @Test func rewindBelowARestoredPrefixIsRefused() throws {
        let kv = try makeKV()
        fill(kv, 0..<200, seed: 1)
        let file = try KVPrefixSnapshotFile.create(in: FileManager.default.temporaryDirectory)
        let receipt = try kv.savePrefix(to: file, deadline: Self.far)
        #expect(kv.canRewind(to: 190))
        try kv.restorePrefix(receipt, from: file)
        #expect(!kv.canRewind(to: 199))
        fill(kv, 200..<210, seed: 1)
        #expect(kv.canRewind(to: 200))
        #expect(!kv.canRewind(to: 199))
        kv.reset()
        #expect(kv.rewindFloor == 0)
    }

    @Test func aCacheOfAnotherShapeIsRefusedAndLeftEmpty() throws {
        let source = try makeKV()
        fill(source, 0..<100, seed: 1)
        let file = try KVPrefixSnapshotFile.create(in: FileManager.default.temporaryDirectory)
        let receipt = try source.savePrefix(to: file, deadline: Self.far)
        let other = try makeKV(capacity: 96)
        fill(other, 0..<50, seed: 2)
        #expect(throws: KVPrefixSnapshotError.geometryMismatch) {
            try other.restorePrefix(receipt, from: file)
        }
        #expect(other.position == 0)
    }

    @Test func fileHasNoNamePrivateModeAndCloseOnExec() throws {
        try withDirectory { directory in
            let file = try KVPrefixSnapshotFile.create(in: directory)
            #expect(try FileManager.default.contentsOfDirectory(atPath: directory.path).isEmpty)
            let status = try file.status()
            #expect(status.st_nlink == 0)
            #expect(status.st_size == 0)
            #expect(status.st_mode & 0o777 == 0o600)
            #expect(fcntl(file.descriptorForTesting, F_GETFD) & FD_CLOEXEC != 0)
            file.close()
            #expect(throws: KVPrefixSnapshotError.closed) { try file.status() }
        }
    }

    @Test func droppingTheFileClosesItsDescriptor() throws {
        var file: KVPrefixSnapshotFile? = try .create(in: FileManager.default.temporaryDirectory)
        let descriptor = try #require(file?.descriptorForTesting)
        let inode = try #require(try file?.status().st_ino)
        file = nil
        var status = stat()
        #expect(fstat(descriptor, &status) != 0 || status.st_ino != inode)
    }

    /// Without F_NOCACHE a save would push streamed experts out of memory.
    @Test(arguments: [256, 251]) func savedPagesStayOutOfThePageCache(position: Int) throws {
        let kv = try makeKV()
        fill(kv, 0..<position, seed: 1)
        let file = try KVPrefixSnapshotFile.create(in: FileManager.default.temporaryDirectory)
        let bytes = try kv.savePrefix(to: file, deadline: Self.far).layout.byteCount
        let map = mmap(nil, bytes, PROT_READ, MAP_SHARED, file.descriptorForTesting, 0)
        try #require(map != MAP_FAILED)
        defer { munmap(map, bytes) }
        let pages = (bytes + Int(getpagesize()) - 1) / Int(getpagesize())
        var resident = [CChar](repeating: 0, count: pages)
        #expect(mincore(map, bytes, &resident) == 0)
        #expect(resident.count { $0 & 1 != 0 } * 20 < pages)
    }

    @Test func aFlippedByteIsCaughtAndNamed() throws {
        let kv = try makeKV()
        fill(kv, 0..<100, seed: 1)
        let file = try KVPrefixSnapshotFile.create(in: FileManager.default.temporaryDirectory)
        let receipt = try kv.savePrefix(to: file, deadline: Self.far)
        let region = try #require(receipt.layout.regions.last { $0.layer == 5 && $0.plane == .value })
        var wrong: UInt8 = 0xA5 ^ pattern(1, 5, 0, key: false)
        #expect(pwrite(file.descriptorForTesting, &wrong, 1, off_t(region.fileOffset)) == 1)
        #expect(throws: KVPrefixSnapshotError.checksumMismatch(layer: 5, plane: .value)) {
            try kv.restorePrefix(receipt, from: file)
        }
        #expect(kv.position == 0)
    }

    @Test func aTruncatedFileIsAShortReadAndLeavesAnEmptyCache() throws {
        let kv = try makeKV()
        fill(kv, 0..<100, seed: 1)
        let file = try KVPrefixSnapshotFile.create(in: FileManager.default.temporaryDirectory)
        let receipt = try kv.savePrefix(to: file, deadline: Self.far)
        #expect(ftruncate(file.descriptorForTesting, off_t(receipt.layout.byteCount / 2)) == 0)
        do {
            try kv.restorePrefix(receipt, from: file)
            Issue.record("a truncated snapshot restored")
        } catch let error as KVPrefixSnapshotError {
            #expect(error.code == "short-read")
        }
        #expect(kv.position == 0)
    }

    @Test func aFullDiskSurfacesItsErrnoAndLeavesTheLiveCacheAlone() throws {
        let kv = try makeKV()
        fill(kv, 0..<100, seed: 1)
        let io = KVPrefixSnapshotIO(write: { _, _, _, _ in errno = ENOSPC; return -1 })
        let file = try KVPrefixSnapshotFile.create(in: FileManager.default.temporaryDirectory, io: io)
        #expect(throws: KVPrefixSnapshotError.systemCall(name: "write", errno: ENOSPC)) {
            try kv.savePrefix(to: file, deadline: Self.far)
        }
        #expect(kv.position == 100)
        #expect(mismatches(kv, position: 100, seed: 1) == 0)
    }

    @Test func interruptedAndPartialWritesAreContinued() throws {
        let kv = try makeKV()
        fill(kv, 0..<100, seed: 1)
        let counter = CallCounter()
        let io = KVPrefixSnapshotIO(write: { fd, bytes, count, offset in
            if counter.next() % 3 == 0 { errno = EINTR; return -1 }
            return pwrite(fd, bytes, max(1, count / 2), offset)
        })
        let file = try KVPrefixSnapshotFile.create(in: FileManager.default.temporaryDirectory, io: io)
        let receipt = try kv.savePrefix(to: file, deadline: Self.far)
        kv.reset()
        fill(kv, 0..<200, seed: 2)
        try kv.restorePrefix(receipt, from: file)
        #expect(mismatches(kv, position: 100, seed: 1) == 0)
    }

    @Test func aPassedDeadlineStopsTheSave() throws {
        let kv = try makeKV()
        fill(kv, 0..<100, seed: 1)
        let file = try KVPrefixSnapshotFile.create(in: FileManager.default.temporaryDirectory)
        do {
            _ = try kv.savePrefix(to: file, deadline: ContinuousClock.now - .seconds(1))
            Issue.record("a save past its deadline succeeded")
        } catch let error as KVPrefixSnapshotError {
            #expect(error.code == "deadline")
        }
    }

    @Test func aCancelledRestoreLeavesAnEmptyCacheAndAUsableFile() throws {
        let kv = try makeKV()
        fill(kv, 0..<100, seed: 1)
        let file = try KVPrefixSnapshotFile.create(in: FileManager.default.temporaryDirectory)
        let receipt = try kv.savePrefix(to: file, deadline: Self.far)
        var pieces = 0
        #expect(throws: CancellationError.self) {
            try kv.restorePrefix(receipt, from: file) {
                pieces += 1
                if pieces == 20 { throw CancellationError() }
            }
        }
        #expect(kv.position == 0)
        try kv.restorePrefix(receipt, from: file)
        #expect(mismatches(kv, position: 100, seed: 1) == 0)
    }

    @Test func anUnwritableDirectoryFailsWithItsErrno() throws {
        let missing = URL(fileURLWithPath: "/nonexistent-\(UUID().uuidString)")
        #expect(throws: KVPrefixSnapshotError.systemCall(name: "open", errno: ENOENT)) {
            try KVPrefixSnapshotFile.create(in: missing)
        }
        #expect(throws: KVPrefixSnapshotError.systemCall(name: "statfs", errno: ENOENT)) {
            try KVPrefixSnapshotFile.volume(of: missing)
        }
    }

    @Test func onlyLocalAPFSIsSupported() {
        #expect(KVPrefixSnapshotVolume(fileSystem: "apfs", isLocal: true, availableBytes: 1).isSupported)
        #expect(!KVPrefixSnapshotVolume(fileSystem: "apfs", isLocal: false, availableBytes: 1).isSupported)
        #expect(!KVPrefixSnapshotVolume(fileSystem: "smbfs", isLocal: false, availableBytes: 1).isSupported)
        #expect(!KVPrefixSnapshotVolume(fileSystem: "exfat", isLocal: true, availableBytes: 1).isSupported)
    }

    @Test func sweepRemovesOnlyEmptyFilesOfDeadOwners() throws {
        let child = Process()
        child.executableURL = URL(fileURLWithPath: "/usr/bin/true")
        try child.run()
        child.waitUntilExit()
        let dead = child.processIdentifier

        try withDirectory { directory in
            let prefix = KVPrefixSnapshotFile.namePrefix
            let orphan = "\(prefix)\(dead)-\(UUID().uuidString)"
            let kept = [
                "\(prefix)\(getpid())-\(UUID().uuidString)",
                "\(prefix)\(dead)-not-a-uuid",
                "\(prefix)notes.txt",
                "unrelated.txt",
            ]
            for name in [orphan] + kept {
                #expect(FileManager.default.createFile(atPath: directory.appendingPathComponent(name).path, contents: nil))
            }
            let withData = "\(prefix)\(dead)-\(UUID().uuidString)"
            try Data([1]).write(to: directory.appendingPathComponent(withData))
            let folder = "\(prefix)\(dead)-\(UUID().uuidString)"
            try FileManager.default.createDirectory(at: directory.appendingPathComponent(folder), withIntermediateDirectories: false)
            let link = "\(prefix)\(dead)-\(UUID().uuidString)"
            try FileManager.default.createSymbolicLink(
                at: directory.appendingPathComponent(link),
                withDestinationURL: directory.appendingPathComponent("unrelated.txt"))

            #expect(try KVPrefixSnapshotFile.sweepAbandoned(in: directory) == 1)
            #expect(Set(try FileManager.default.contentsOfDirectory(atPath: directory.path))
                == Set(kept + [withData, folder, link]))
        }
    }

    /// The property the split relies on: stopping at an aligned prefix and
    /// resuming runs the very chunks one whole prefill would have run.
    @Test func splittingAtAnAlignedPrefixPlansTheSameChunks() {
        for chunk in PrefillRuntimeConfig.allowedChunkTokens {
            let config = RuntimeConfiguration(prefillChunkTokens: chunk).prefillConfig
            for total in [chunk + 1, chunk * 3 - 1, chunk * 3, chunk * 3 + 1, chunk * 9 + 31] {
                for wanted in [chunk, chunk * 2 + 1, total - 1] where wanted < total {
                    let split = config.alignedPrefixLength(wanted)
                    #expect(split <= wanted && split % chunk == 0)
                    let whole = PrefillChunkPlanner.spans(tokenCount: total, startPosition: 0, config: config)
                    let parts = PrefillChunkPlanner.spans(tokenCount: split, startPosition: 0, config: config)
                        + PrefillChunkPlanner.spans(tokenCount: total - split, startPosition: split, config: config)
                    #expect(whole.map { [$0.startPosition, $0.tokenCount] }
                        == parts.map { [$0.startPosition, $0.tokenCount] })
                }
            }
        }
        #expect(PrefillRuntimeConfig.defaultChunked.alignedPrefixLength(0) == 0)
        #expect(PrefillRuntimeConfig.defaultChunked.alignedPrefixLength(127) == 0)
    }
}

private final class CallCounter: Sendable {
    private let count = Mutex(0)
    func next() -> Int { count.withLock { $0 += 1; return $0 } }
}

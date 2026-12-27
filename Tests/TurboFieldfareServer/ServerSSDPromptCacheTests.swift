import Darwin
import Foundation
import Metal
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareServerCore

/// A small real KV cache whose rows are a function of the token at that row, so
/// a restore of the wrong prompt cannot look right.
private final class FakePrefixKV: KVSlotSource {
    let kv: KVCacheManager
    var saveError: (any Error)?
    var restoreError: (any Error)?

    init() throws {
        kv = try KVCacheManager(device: MetalContext().device, config: .gemma4_26B_A4B, maxContext: 256,
                                fp16RingEnabled: true, slidingWindow: 64, fp16RingCapacityOverride: 80)
    }

    var position: Int { kv.position }

    func prefixByteCount(tokenCount: Int) throws -> Int {
        try KVPrefixLayout(position: tokenCount, geometry: kv.prefixGeometry).byteCount
    }

    /// Stands in for a prefill of everything the KV does not hold yet.
    func compute(_ tokenIDs: [Int32], from cached: Int) {
        if cached == 0 { kv.reset() }
        #expect(kv.position == cached)
        for position in cached..<tokenIDs.count {
            for layer in 0..<30 {
                for slot in [kv.kSlot(layer: layer, position: position), kv.vSlot(layer: layer, position: position)] {
                    memset(slot.buffer.contents() + slot.offset, tokenIDs[position] & 0xFF, kv.stride(layer: layer))
                }
            }
            kv.advance()
        }
    }

    func save(to file: KVPrefixSnapshotFile, deadline: ContinuousClock.Instant) throws -> KVPrefixSnapshotReceipt {
        if let saveError { throw saveError }
        return try kv.savePrefix(to: file, deadline: deadline)
    }

    func restore(_ receipt: KVPrefixSnapshotReceipt, from file: KVPrefixSnapshotFile) throws {
        if let restoreError {
            kv.reset()
            throw restoreError
        }
        try kv.restorePrefix(receipt, from: file)
    }

    func holds(_ tokenIDs: [Int32]) -> Bool {
        guard kv.position == tokenIDs.count else { return false }
        return tokenIDs.indices.suffix(64).allSatisfy { position in
            [0, 5].allSatisfy { layer in
                let slot = kv.vSlot(layer: layer, position: position)
                return slot.buffer.contents().load(fromByteOffset: slot.offset, as: UInt8.self)
                    == UInt8(tokenIDs[position] & 0xFF)
            }
        }
    }
}

private final class Fixture {
    var lines: [String] = []
    var files: [KVPrefixSnapshotFile] = []
    var available = 1 << 40
    var volumeError: (any Error)?
    var time = ContinuousClock.now
    let kv: FakePrefixKV
    var live = ServerPromptCache()
    private(set) var cache: ServerSSDPromptCache!

    init(slots: Int = 2, configure: (inout ServerSSDPromptCachePolicy) -> Void = { _ in }) throws {
        kv = try FakePrefixKV()
        var policy = ServerSSDPromptCachePolicy(slots: slots)
        policy.minimumTokens = 8
        policy.freeBytesFloor = 1_000
        configure(&policy)
        cache = ServerSSDPromptCache(
            policy: policy,
            volume: { [unowned self] in
                if let volumeError { throw volumeError }
                return KVPrefixSnapshotVolume(fileSystem: "apfs", isLocal: true, availableBytes: available)
            },
            makeFile: { [unowned self] in
                let file = try KVPrefixSnapshotFile.create(in: FileManager.default.temporaryDirectory)
                files.append(file)
                return file
            },
            now: { [unowned self] in time },
            log: { [unowned self] in lines.append($0) })
        cache.open()
    }

    /// One new chat: a shared system prompt, then two tokens of its own.
    /// Returns how many tokens came from SSD.
    @discardableResult
    func request(_ system: Int32, length: Int = 100) throws -> Int {
        let prompt = prompt(system, length: length)
        let restored = try cache.restoreSystemPrompt(for: prompt, into: kv)
        if restored > 0 { #expect(kv.holds(Array(prompt.prefix(restored)))) }
        if cache.shouldSaveSystemPrompt(boundary: length, restored: restored, promptCount: prompt.count, kv: kv) {
            kv.compute(Array(prompt.prefix(length)), from: restored)
            cache.saveSystemPrompt(Array(prompt.prefix(length)), kv: kv)
        }
        return restored
    }

    func prompt(_ system: Int32, length: Int = 100) -> [Int32] {
        (0..<Int32(length)).map { system &* 17 &+ $0 } + [200, 201]
    }

    static let domain = ServerPromptCacheDomain(
        modelID: "m", sourceSnapshotHash: nil, runtimeProfileHash: "r", maximumContext: 256,
        kvStorage: "fp16", fp16RingEnabled: true, templateSHA256: "t")

    /// A finished chat. `turns` grows the token history the way a next turn does.
    func chat(_ name: Int32, turns: Int = 1) -> ServerPromptCacheEntry {
        let count = 60 + turns * 20
        return ServerPromptCacheEntry(
            domain: Self.domain,
            inputMessages: (0..<turns).map { .init(role: .user, content: "chat \(name) turn \($0)") },
            inputImageIdentities: Array(repeating: [], count: turns),
            tools: [],
            assistantTurn: .init(message: .init(role: .assistant, content: "a"), rawStopReason: .endOfTurn),
            kvBackedTokenIDs: (0..<Int32(count)).map { name &* 29 &+ $0 },
            uncommittedBoundaryTokenIDs: [106],
            kvPosition: count)
    }

    func makeLive(_ entry: ServerPromptCacheEntry) {
        kv.compute(entry.kvBackedTokenIDs, from: 0)
        live = ServerPromptCache(entry: entry)
    }

    /// A request that misses the live chat and continues `wanted`, if anything.
    func swap(to wanted: ServerPromptCacheEntry?, promptIDs: [Int32]? = nil) throws -> ServerPromptCacheMatch? {
        try cache.swapChat(live: &live, promptIDs: promptIDs, kv: kv) { saved in
            saved.entry == wanted
                ? .hit(effectivePromptIDs: wanted!.kvBackedTokenIDs + [1], cachedPromptTokens: wanted!.kvPosition)
                : .miss(.historyDiverged)
        }
    }

    func damageNewest() {
        var wrong: UInt8 = 0xEE
        #expect(pwrite(files.last!.descriptorForTesting, &wrong, 1, 0) == 1)
    }

    func isOpen(_ file: KVPrefixSnapshotFile) -> Bool { (try? file.status()) != nil }
    func logged(_ text: String) -> Bool { lines.contains { $0.contains(text) } }
}

@Suite("Server SSD prompt cache: system prompts", .serialized)
struct ServerSSDPromptCacheTests {
    @Test func firstRequestSavesAndTheNextChatRestores() throws {
        let f = try Fixture()
        #expect(try f.request(1) == 0)
        #expect(try f.request(2) == 0)
        #expect(try f.request(1) == 100)
        #expect(f.cache.status.saves == 2)
        #expect(f.cache.status.restores == 1)
        #expect(f.cache.status.restoredTokens == 100)
    }

    @Test func aNewPromptOverwritesTheLeastRecentlyUsed() throws {
        let f = try Fixture()
        try f.request(1)
        try f.request(2)
        try f.request(1)
        try f.request(3)
        #expect(f.files.map(f.isOpen) == [true, false, true])
        #expect(try f.request(1) == 100)
        #expect(try f.request(2) == 0)
    }

    @Test func longestExactPromptWinsAndExtendsWithoutRepeatingWork() throws {
        let f = try Fixture(slots: 3)
        try f.request(1, length: 60)
        #expect(try f.request(1, length: 100) == 60)
        #expect(try f.request(1, length: 100) == 100)

        var edited = f.prompt(1)
        edited[59] += 1
        #expect(try f.cache.restoreSystemPrompt(for: edited, into: f.kv) == 0)
    }

    /// Prefill needs at least one token left to produce logits from.
    @Test func aSavedPromptEqualToTheWholeRequestIsNotUsed() throws {
        let f = try Fixture()
        try f.request(1)
        let whole = Array(f.prompt(1).prefix(100))
        #expect(try f.cache.restoreSystemPrompt(for: whole, into: f.kv) == 0)
        #expect(!f.cache.shouldSaveSystemPrompt(boundary: 100, restored: 0, promptCount: 100, kv: f.kv))
    }

    @Test func skippedSavesAreCountedByReason() throws {
        let bytes = try FakePrefixKV().prefixByteCount(tokenCount: 100)
        let short = try Fixture { $0.minimumTokens = 101 }
        try short.request(1)
        try short.request(1)
        #expect(short.cache.status.skipped == ["below-minimum": 2])
        #expect(!short.logged("skipped"))

        let low = try Fixture()
        low.available = 1_000 + bytes - 1
        try low.request(1)
        #expect(low.cache.status.skipped == ["low-disk": 1])
        low.available += 1
        try low.request(1)
        #expect(low.cache.status.saves == 1)

        let capped = try Fixture { $0.maximumBytes = bytes - 1 }
        try capped.request(1)
        #expect(capped.cache.status.skipped == ["no-room": 1])
        #expect(capped.files.isEmpty)
    }

    @Test func theByteLimitOverwritesOnlyAsManyAsItMust() throws {
        let bytes = try FakePrefixKV().prefixByteCount(tokenCount: 100)
        let f = try Fixture(slots: 4) { $0.maximumBytes = bytes * 2 }
        for system in 1...3 { try f.request(Int32(system)) }
        #expect(f.files.map(f.isOpen) == [false, true, true])
        #expect(f.cache.status.bytes == bytes * 2)
    }

    @Test func aFailedSaveKeepsTheOlderSlotAndFreesItsFile() throws {
        let f = try Fixture(slots: 1)
        try f.request(1)
        f.kv.saveError = KVPrefixSnapshotError.systemCall(name: "write", errno: ENOSPC)
        try f.request(2)
        #expect(f.files.map(f.isOpen) == [true, false])
        #expect(f.logged("save failed reason=write-failed"))
        #expect(f.cache.status.lastError == "write-failed")
        #expect(try f.request(1) == 100)
    }

    /// Three slow saves on a busy Mac used to end saving until a restart.
    @Test func repeatedSaveFailuresPauseSavingAndThenRecover() throws {
        let f = try Fixture()
        try f.request(1)
        f.kv.saveError = KVPrefixSnapshotError.systemCall(name: "write", errno: EIO)
        for system in 2...4 { try f.request(Int32(system)) }
        #expect(f.cache.status.state == .savingPaused)
        f.kv.saveError = nil
        try f.request(5)
        #expect(f.cache.status.skipped == ["saving-paused": 1])
        #expect(try f.request(1) == 100)

        f.time += .seconds(5 * 60)
        try f.request(5)
        #expect(f.cache.status.state == .on)
        #expect(try f.request(5) == 100)
    }

    /// A good read in between does not clear the count: a disk that returned
    /// wrong bytes twice is not one to keep trusting.
    @Test func aDamagedSlotFallsBackToPrefillAndASecondDisablesTheCache() throws {
        let f = try Fixture()
        try f.request(1)
        f.damageNewest()
        #expect(try f.request(1) == 0)
        #expect(f.logged("reason=checksum-mismatch"))
        #expect(f.cache.status.state == .on)
        #expect(try f.request(1) == 100)

        f.damageNewest()
        #expect(try f.request(1) == 0)
        #expect(f.kv.position == 0)
        #expect(f.cache.status.state == .disabled)
        #expect(!f.files.contains(where: f.isOpen))
    }

    @Test func aCancelledRestoreReachesTheCallerAndKeepsTheSlot() throws {
        let f = try Fixture()
        try f.request(1)
        f.kv.restoreError = CancellationError()
        #expect(throws: CancellationError.self) { try f.request(1) }
        f.kv.restoreError = nil
        #expect(try f.request(1) == 100)
    }

    /// Only the file's own errors say the saved copy is bad.
    @Test func aRestoreThatFailsForAnotherReasonKeepsTheSlot() throws {
        struct UnrelatedReadError: Error {}
        let f = try Fixture()
        try f.request(1)
        f.kv.restoreError = UnrelatedReadError()
        #expect(try f.request(1) == 0)
        #expect(f.logged("restore failed"))
        #expect(!f.logged("reason=unreadable"))
        f.kv.restoreError = nil
        #expect(try f.request(1) == 100)
        #expect(f.cache.status.saves == 1)
        #expect(f.cache.status.slots == 1)
    }

    @Test func idleSlotsAreReleased() throws {
        let f = try Fixture()
        try f.request(1)
        f.time += .seconds(12 * 60 * 60)
        try f.request(2)
        f.time += .seconds(12 * 60 * 60)
        f.cache.releaseUnneeded()
        #expect(f.files.map(f.isOpen) == [false, true])
        #expect(f.logged("reason=idle"))
    }

    @Test func aFullDiskGetsBackOnlyWhatItNeeds() throws {
        let bytes = try FakePrefixKV().prefixByteCount(tokenCount: 100)
        let f = try Fixture(slots: 3)
        for system in 1...3 { try f.request(Int32(system)) }
        f.available = 1_000 - bytes - 1
        f.cache.releaseUnneeded()
        #expect(f.files.map(f.isOpen) == [false, false, true])
        #expect(f.logged("reason=low-disk"))
    }

    /// Shutdown is an actor call, so it can land while a prefill is suspended.
    @Test func closeReleasesEverySlotAndRefusesLaterWork() throws {
        let f = try Fixture()
        try f.request(1)
        try f.request(2)
        f.cache.close()
        f.cache.saveSystemPrompt(f.prompt(3), kv: f.kv)
        #expect(!f.files.contains(where: f.isOpen))
        #expect(f.files.count == 2)
        #expect(f.cache.status.bytes == 0)
        #expect(f.cache.status.state == .closed)
        #expect(try f.request(1) == 0)
        f.makeLive(f.chat(1))
        #expect(try f.swap(to: nil) == nil)
        #expect(f.live.entry != nil)
    }

    @Test func aFailedOpenReportsItsCause() {
        var lines: [String] = []
        let cache = ServerSSDPromptCache(
            policy: ServerSSDPromptCachePolicy(slots: 1),
            volume: { throw KVPrefixSnapshotError.systemCall(name: "statfs", errno: EACCES) },
            log: { lines.append($0) })
        cache.open()
        #expect(cache.status.state == .disabled)
        #expect(cache.status.lastError == "statfs-failed")
        #expect(lines.contains { $0.contains("errno \(EACCES)") })
    }

    @Test func anUnsupportedVolumeDisablesTheCache() {
        let cache = ServerSSDPromptCache(
            policy: ServerSSDPromptCachePolicy(slots: 1),
            volume: { KVPrefixSnapshotVolume(fileSystem: "exfat", isLocal: true, availableBytes: 1 << 40) },
            log: { _ in })
        cache.open()
        #expect(cache.status.state == .disabled)
    }

    @Test func aFailedSweepOfOldFilesDoesNotTurnTheCacheOff() {
        var lines: [String] = []
        let cache = ServerSSDPromptCache(
            policy: ServerSSDPromptCachePolicy(slots: 1),
            directory: URL(fileURLWithPath: "/nonexistent-\(UUID().uuidString)"),
            volume: { KVPrefixSnapshotVolume(fileSystem: "apfs", isLocal: true, availableBytes: 1 << 40) },
            log: { lines.append($0) })
        cache.open()
        #expect(cache.status.state == .on)
        #expect(lines.contains { $0.hasPrefix("sweep failed") })
    }

    @Test func logsCarryNoTokenIDsOrText() throws {
        let f = try Fixture(slots: 1)
        try f.request(4_000)
        try f.request(4_000)
        f.makeLive(f.chat(5_000))
        _ = try f.swap(to: nil)
        f.cache.close()
        let ids = Set((f.prompt(4_000) + f.chat(5_000).kvBackedTokenIDs).map(String.init))
        for line in f.lines {
            #expect(ids.isDisjoint(with: line.split { !$0.isNumber }.map(String.init)), "\(line)")
            #expect(!line.contains("turn"))
        }
    }
}

@Suite("Server SSD prompt cache: whole chats", .serialized)
struct ServerSSDChatSwapTests {
    @Test func aChatPushedOutByAnotherComesBackWhole() throws {
        let f = try Fixture()
        let (a, b) = (f.chat(1), f.chat(2))
        f.makeLive(a)
        #expect(try f.swap(to: nil) == nil)
        #expect(f.live.entry == nil)

        f.makeLive(b)
        #expect(try f.swap(to: a) == .hit(effectivePromptIDs: a.kvBackedTokenIDs + [1], cachedPromptTokens: 80))
        #expect(f.live.entry == a)
        #expect(f.kv.holds(a.kvBackedTokenIDs))

        #expect(try f.swap(to: b) != nil)
        #expect(f.kv.holds(b.kvBackedTokenIDs))
        // `a` had not changed since it was saved, so it was not written again.
        #expect(f.cache.status.saves == 2)
    }

    @Test func aLongerCopyReplacesTheOlderOneOfTheSameChat() throws {
        let f = try Fixture(slots: 3)
        f.makeLive(f.chat(1))
        _ = try f.swap(to: nil)
        f.makeLive(f.chat(2))
        _ = try f.swap(to: nil)
        f.makeLive(f.chat(1, turns: 2))
        _ = try f.swap(to: nil)
        #expect(f.files.map(f.isOpen) == [false, true, true])
        #expect(f.logged("reason=superseded"))
    }

    @Test func theLongestMatchingChatIsRestored() throws {
        let f = try Fixture(slots: 3)
        for chat in [f.chat(1, turns: 3), f.chat(2)] {
            f.makeLive(chat)
            _ = try f.swap(to: nil)
        }
        let match = try f.cache.swapChat(live: &f.live, promptIDs: nil, kv: f.kv) {
            .hit(effectivePromptIDs: [], cachedPromptTokens: $0.entry!.kvPosition)
        }
        #expect(match == .hit(effectivePromptIDs: [], cachedPromptTokens: 120))
    }

    /// With one slot, saving the old chat would delete what the request needs.
    @Test func savingAChatNeverOverwritesWhatTheRequestIsAboutToRestore() throws {
        let f = try Fixture(slots: 1)
        try f.request(1)
        f.makeLive(f.chat(7))
        #expect(try f.swap(to: nil, promptIDs: f.prompt(1)) == nil)
        #expect(f.cache.status.skipped == ["no-room": 1])
        #expect(try f.request(1) == 100)

        let g = try Fixture(slots: 1)
        let a = g.chat(1)
        g.makeLive(a)
        _ = try g.swap(to: nil)
        g.makeLive(g.chat(2))
        #expect(try g.swap(to: a) != nil)
        #expect(g.kv.holds(a.kvBackedTokenIDs))
    }

    @Test func aFailedRestoreLeavesNoLiveChatAndAnEmptyKV() throws {
        let f = try Fixture()
        let a = f.chat(1)
        f.makeLive(a)
        _ = try f.swap(to: nil)
        f.damageNewest()
        #expect(try f.swap(to: a) == nil)
        #expect(f.live.entry == nil)
        #expect(f.kv.position == 0)
    }

    @Test func aCancelledRestoreLeavesNoLiveChatAndKeepsTheSavedOne() throws {
        let f = try Fixture()
        let a = f.chat(1)
        f.makeLive(a)
        _ = try f.swap(to: nil)
        f.kv.restoreError = CancellationError()
        #expect(throws: CancellationError.self) { try f.swap(to: a) }
        #expect(f.live.entry == nil)
        f.kv.restoreError = nil
        #expect(try f.swap(to: a) != nil)
    }

    /// The entry describes tokens; saving other rows under it would be wrong.
    @Test func aLiveChatTheKVNoLongerHoldsIsNotSaved() throws {
        let f = try Fixture()
        f.makeLive(f.chat(1))
        f.kv.kv.reset()
        _ = try f.swap(to: nil)
        #expect(f.files.isEmpty)
        #expect(f.live.entry == nil)
    }

    @Test func aFailedSaveStillRestoresTheWantedChat() throws {
        let f = try Fixture()
        let a = f.chat(1)
        f.makeLive(a)
        _ = try f.swap(to: nil)
        f.makeLive(f.chat(2))
        f.kv.saveError = KVPrefixSnapshotError.systemCall(name: "write", errno: ENOSPC)
        #expect(try f.swap(to: a) != nil)
        #expect(f.kv.holds(a.kvBackedTokenIDs))
    }

    /// The real matcher, so a saved chat gets no looser a match than a live one.
    @Test func theLiveMatchingRulesDecideWhatContinuesASavedChat() async throws {
        let tokenizer = try await GFTokenizer.load()
        let f = try Fixture()
        let a = f.chat(1)
        func ask(_ messages: [GFTokenizer.Message], images: [[String]] = []) throws -> ServerPromptCacheMatch? {
            f.live.invalidate()
            let request = ValidatedChatRequest(
                messages: messages, imageIdentities: images, tools: [], stream: false, includeUsage: false,
                generationConfig: GenerationConfig(maxNewTokens: 16, temperature: 0),
                maximumCompletionTokens: 16)
            return try f.cache.swapChat(live: &f.live, promptIDs: nil, kv: f.kv) {
                $0.match(domain: Fixture.domain, request: request, renderedPromptIDs: nil, tokenizer: tokenizer)
            }
        }
        f.makeLive(a)
        _ = try f.swap(to: nil)
        let history = a.inputMessages + [a.assistantTurn.message]
        let next = GFTokenizer.Message(role: .user, content: "next")
        #expect(try ask([.init(role: .user, content: "other")] + [a.assistantTurn.message, next]) == nil)
        #expect(try ask(history + [next], images: [["picture"], [], []]) == nil)
        #expect(try ask(history + [next], images: [[], [], ["picture"]]) == .renderThenResume(cachedPromptTokens: 80))
        guard case .hit(let ids, let cached) = try ask(history + [next]) else {
            Issue.record("the saved chat was not continued")
            return
        }
        #expect(cached == 80)
        #expect(ids == a.kvBackedTokenIDs + tokenizer.encodeTextContinuation(userContent: "next"))
    }
}

@Suite("Server system prefix boundary")
struct ServerSystemPrefixBoundaryTests {
    private let end: Int32 = 106

    private func locate(_ ids: [Int32], _ roles: [GFTokenizer.Role], tools: Bool = false) -> Int? {
        ServerSystemPrefixBoundary.locate(
            promptIDs: ids, messages: roles.map { .init(role: $0, content: "x") },
            hasTools: tools, endOfTurnID: end)
    }

    @Test func countsLeadingSystemTurnsOnly() {
        let ids: [Int32] = [2, 5, end, 6, end, 7, end, 8]
        #expect(locate(ids, [.system, .user]) == 3)
        #expect(locate(ids, [.system, .developer, .user]) == 5)
        #expect(locate(ids, [.user], tools: true) == 3)
        #expect(locate(ids, [.system, .user], tools: true) == 3)
        #expect(locate(ids, [.user]) == nil)
        #expect(locate([2, 5], [.system, .user]) == nil)
    }

    /// Every prompt shape the template opens with, on the real template. If it
    /// changed, each chat would miss and save again.
    @Test func realTemplatesEndTheSharedPartWhereTheUserTurnStarts() async throws {
        let tokenizer = try await GFTokenizer.load()
        let tool = GFTokenizer.FunctionDefinition(
            name: "read", description: "Reads.",
            parameters: .object(["type": .string("object"), "properties": .object([:])]))
        let system = GFTokenizer.Message(role: .system, content: "Be brief.")
        let more = GFTokenizer.Message(role: .system, content: "Be kind.")
        for (messages, tools) in [([system], []), ([system, more], []), ([], [tool]),
                                  ([system], [tool]), ([system, more], [tool])]
            as [([GFTokenizer.Message], [GFTokenizer.FunctionDefinition])] {
            let prompts = try ["one", "two"].map { question in
                let all = messages + [.init(role: .user, content: question)]
                return tools.isEmpty
                    ? tokenizer.encode(try tokenizer.applyChatTemplate(all), addBOS: false)
                    : try tokenizer.encodeToolChat(messages: all, tools: tools)
            }
            let ends = prompts.map {
                ServerSystemPrefixBoundary.locate(
                    promptIDs: $0, messages: messages + [.init(role: .user, content: "")],
                    hasTools: !tools.isEmpty, endOfTurnID: tokenizer.endOfTurnID)
            }
            let end = try #require(ends[0])
            #expect(ends[1] == end)
            #expect(prompts[0].prefix(end) == prompts[1].prefix(end))
            let text = tokenizer.decode(Array(prompts[0].dropFirst(end)), skipSpecialTokens: false)
            #expect(text.drop(while: \.isNewline).hasPrefix("<|turn>user\n"))
        }
    }

    /// The captured client requests: same system prompt and tools, different
    /// messages. The boundary must land after all of the first and before any
    /// of the second.
    @Test func capturedClientRequestsShareTheirWholeBoundary() async throws {
        let tokenizer = try await GFTokenizer.load()
        var prefixes: [[Int32]] = []
        for name in ["opencode-1.15.11-initial.json", "opencode-1.15.11-tool-result.json"] {
            let url = try #require(Bundle.module.url(forResource: name, withExtension: nil, subdirectory: "Fixtures"))
            let request = try OpenAIRequestValidator.validate(
                JSONDecoder().decode(OpenAIChatRequest.self, from: Data(contentsOf: url)),
                modelID: "gemma-4-26b-a4b-it")
            let ids = try tokenizer.encodeToolChat(messages: request.messages, tools: request.tools)
            let boundary = try #require(ServerSystemPrefixBoundary.locate(
                promptIDs: ids, messages: request.messages,
                hasTools: !request.tools.isEmpty, endOfTurnID: tokenizer.endOfTurnID))
            #expect(boundary > 1_024)
            prefixes.append(Array(ids.prefix(boundary)))
        }
        #expect(prefixes[0] == prefixes[1])
    }
}

@Suite("Server SSD prompt cache flags")
struct ServerSSDPromptCacheArgumentTests {
    private func parse(_ extra: String...) throws -> ServerArguments {
        try ServerArguments.parse(["--model", "model.gturbo"] + extra)
    }

    @Test func offByDefaultAndWhenZero() throws {
        #expect(try parse().promptSSDCache == nil)
        #expect(try parse("--prompt-ssd-cache-slots", "0").promptSSDCache == nil)
    }

    @Test func slotsAndLimitAreParsed() throws {
        #expect(try parse("--prompt-ssd-cache-slots", "4").promptSSDCache
            == ServerSSDPromptCachePolicy(slots: 4, maximumGB: 4))
        let sized = try parse("--prompt-ssd-cache-slots", "16", "--prompt-ssd-cache-max-gb", "8")
        #expect(sized.promptSSDCache?.maximumBytes == 8 << 30)
    }

    @Test(arguments: [
        ["--prompt-ssd-cache-slots", "17"], ["--prompt-ssd-cache-slots", "-1"], ["--prompt-ssd-cache-slots", "x"],
        ["--prompt-ssd-cache-slots", "1", "--prompt-ssd-cache-max-gb", "0"],
        ["--prompt-ssd-cache-max-gb", "4"],
        ["--prompt-ssd-cache-slots", "1", "--prompt-cache-mode", "off"],
        ["--prompt-ssd-cache-slots", "1", "--prefill", "off"],
    ])
    func contradictoryOrOutOfRangeFlagsAreRefused(_ flags: [String]) {
        #expect(throws: ServerArgumentError.self) {
            try ServerArguments.parse(["--model", "model.gturbo"] + flags)
        }
    }
}

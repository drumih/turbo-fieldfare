import Foundation
import Synchronization
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareAppCore

/// A small real KV cache whose rows follow the token at that row, so bringing
/// back the wrong chat cannot look right.
private final class FakeChatKV: KVSlotSource {
    let kv: KVCacheManager
    var saveError: (any Error)?
    var restoreError: (any Error)?

    init() throws {
        kv = try KVCacheManager(device: MetalContext().device, config: .gemma4_26B_A4B, maxContext: 512,
                                fp16RingEnabled: true, slidingWindow: 64, fp16RingCapacityOverride: 80)
    }

    var position: Int { kv.position }

    func prefixByteCount(tokenCount: Int) throws -> Int {
        try KVPrefixLayout(position: tokenCount, geometry: kv.prefixGeometry).byteCount
    }

    func compute(_ tokenIDs: [Int32]) {
        kv.reset()
        for token in tokenIDs {
            for layer in 0..<30 {
                for slot in [kv.kSlot(layer: layer, position: kv.position),
                             kv.vSlot(layer: layer, position: kv.position)] {
                    memset(slot.buffer.contents() + slot.offset, token & 0xFF, kv.stride(layer: layer))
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
        kv.position == tokenIDs.count && tokenIDs.indices.suffix(64).allSatisfy { position in
            // One sliding layer and one full one.
            [0, 5].allSatisfy { layer in
                let slot = kv.kSlot(layer: layer, position: position)
                return slot.buffer.contents().load(fromByteOffset: slot.offset, as: UInt8.self)
                    == UInt8(tokenIDs[position] & 0xFF)
            }
        }
    }
}

@Suite struct AppChatSlotsTests {
    private static func slots(_ count: Int = 2, available: Int = 1 << 40) -> AppChatSlots {
        AppChatSlots(count: count, volume: {
            KVPrefixSnapshotVolume(fileSystem: "apfs", isLocal: true, availableBytes: available)
        }, log: { _ in })
    }

    private static func chat(_ name: Int32, tokens: Int = 200) -> [Int32] {
        (0..<Int32(tokens)).map { name &* 29 &+ $0 }
    }

    private func save(_ tokens: [Int32], images: [String?] = [], epoch: UUID = UUID(),
                      protecting: Int? = nil, in slots: AppChatSlots, _ kv: FakeChatKV) {
        kv.compute(tokens)
        slots.save(tokenIDs: tokens, images: images, epoch: epoch, protecting: protecting, kv: kv)
    }

    @Test func aSavedChatComesBackWithItsOwnContents() throws {
        let (slots, kv) = (Self.slots(), try FakeChatKV())
        save(Self.chat(1), in: slots, kv)
        save(Self.chat(2), in: slots, kv)
        let id = try #require(slots.slot(tokenIDs: Self.chat(1), images: []))
        #expect(try slots.restore(id, into: kv))
        #expect(kv.holds(Self.chat(1)))
        #expect(slots.status.restores == 1)
    }

    /// A transcript that differs in any way has to be processed again.
    @Test func aChatThatDiffersFromItsRecordIsNotMatched() throws {
        let (slots, kv) = (Self.slots(), try FakeChatKV())
        save(Self.chat(1), images: ["a"], in: slots, kv)
        var edited = Self.chat(1)
        edited[10] += 1
        #expect(slots.slot(tokenIDs: Self.chat(1), images: ["a"]) != nil)
        #expect(slots.slot(tokenIDs: edited, images: ["a"]) == nil)
        #expect(slots.slot(tokenIDs: Self.chat(1, tokens: 199), images: ["a"]) == nil)
        #expect(slots.slot(tokenIDs: Self.chat(1, tokens: 201), images: ["a"]) == nil)
    }

    /// Two pictures become the same placeholder tokens, so only the digests can
    /// tell their chats apart.
    @Test func imagesMustMatchInContentCountAndOrder() throws {
        let (slots, kv) = (Self.slots(), try FakeChatKV())
        save(Self.chat(1), images: ["a", "b"], in: slots, kv)
        for wrong: [String?] in [["b", "a"], ["a"], ["a", "b", "c"], ["a", nil], []] {
            #expect(slots.slot(tokenIDs: Self.chat(1), images: wrong) == nil)
        }
        #expect(slots.slot(tokenIDs: Self.chat(1), images: ["a", "b"]) != nil)
    }

    @Test func aChatWithAnUnknownImageIsNeverSaved() throws {
        let (slots, kv) = (Self.slots(), try FakeChatKV())
        save(Self.chat(1), images: ["a", nil], in: slots, kv)
        #expect(slots.status.chats == 0)
        #expect(slots.slot(tokenIDs: Self.chat(1), images: ["a", nil]) == nil)
    }

    /// The open chat's old copy used to keep its slot, so "2 chats" helped with
    /// only one besides the open one and this rotation missed every other time.
    @Test func asManyChatsAsTheSettingSaysCanBeRotatedBesidesTheOpenOne() throws {
        let (slots, kv) = (Self.slots(2), try FakeChatKV())
        var chats = (Int32(1)...3).map { Self.chat($0) }
        for chat in chats.prefix(2) { save(chat, in: slots, kv) }
        kv.compute(chats[2])
        var open = 2
        for next in [0, 1, 2, 0, 1, 2] {
            let wanted = try #require(slots.slot(tokenIDs: chats[next], images: []))
            slots.save(tokenIDs: chats[open], images: [], epoch: UUID(), protecting: wanted, kv: kv)
            #expect(try slots.restore(wanted, into: kv))
            #expect(kv.holds(chats[next]))
            #expect(slots.status.chats == 2)
            chats[next].append(7)
            kv.compute(chats[next])
            open = next
        }
    }

    @Test func theLeastRecentlyUsedChatIsOverwritten() throws {
        let (slots, kv) = (Self.slots(2), try FakeChatKV())
        for name in Int32(1)...3 { save(Self.chat(name), in: slots, kv) }
        #expect(slots.slot(tokenIDs: Self.chat(1), images: []) == nil)
        #expect(slots.slot(tokenIDs: Self.chat(2), images: []) != nil)
        #expect(slots.status.chats == 2)
    }

    /// Room for the outgoing chat is made on the promise that the wanted slot
    /// goes. When it does not, the limit still holds.
    @Test func aRestoreThatIsCancelledOrFailsLeavesNoMoreThanTheLimit() throws {
        for error in [CancellationError() as any Error, POSIXError(.EIO)] {
            let (slots, kv) = (Self.slots(2), try FakeChatKV())
            save(Self.chat(1), in: slots, kv)
            save(Self.chat(2), in: slots, kv)
            let wanted = try #require(slots.slot(tokenIDs: Self.chat(1), images: []))
            save(Self.chat(3), protecting: wanted, in: slots, kv)
            kv.restoreError = error
            if error is CancellationError {
                #expect(throws: CancellationError.self) { try slots.restore(wanted, into: kv) }
            } else {
                #expect(try !slots.restore(wanted, into: kv))
            }
            #expect(kv.position == 0)
            #expect(slots.status.chats == 2)
            #expect(slots.slot(tokenIDs: Self.chat(3), images: []) != nil)
        }
    }

    /// Restoring such a slot would put the wrong rows under the chat's tokens.
    @Test func aKVThatIsNotExactlyTheChatIsNeverSaved() throws {
        let (slots, kv) = (Self.slots(), try FakeChatKV())
        kv.compute(Self.chat(1, tokens: 201))
        slots.save(tokenIDs: Self.chat(1), images: [], epoch: UUID(), protecting: nil, kv: kv)
        #expect(slots.status.chats == 0)
        #expect(slots.status.problem == "position-mismatch")
    }

    @Test func aCountOutsideTheRangeEmptiesTheSlotsInsteadOfCrashing() throws {
        let (slots, kv) = (Self.slots(), try FakeChatKV())
        save(Self.chat(1), in: slots, kv)
        slots.setCount(-1)
        #expect(slots.status.chats == 0)
        #expect(slots.status.limit == 0)
    }

    @Test func aLongerCopyOfAChatReplacesTheShorterOne() throws {
        let (slots, kv) = (Self.slots(4), try FakeChatKV())
        save(Self.chat(1), in: slots, kv)
        save(Self.chat(2), in: slots, kv)
        save(Self.chat(1, tokens: 260), in: slots, kv)
        save(Self.chat(1, tokens: 260), in: slots, kv)
        #expect(slots.status.chats == 2)
        #expect(slots.slot(tokenIDs: Self.chat(1), images: []) == nil)
        #expect(slots.slot(tokenIDs: Self.chat(1, tokens: 260), images: []) != nil)
        #expect(slots.slot(tokenIDs: Self.chat(2), images: []) != nil)
    }

    @Test func aDeletedChatIsDroppedAndNeverSavedAgain() throws {
        let (slots, kv) = (Self.slots(), try FakeChatKV())
        let (deleted, kept) = (UUID(), UUID())
        save(Self.chat(1), epoch: deleted, in: slots, kv)
        save(Self.chat(2), epoch: kept, in: slots, kv)
        slots.forget([deleted])
        #expect(slots.slot(tokenIDs: Self.chat(1), images: []) == nil)
        #expect(slots.slot(tokenIDs: Self.chat(2), images: []) != nil)
        save(Self.chat(1, tokens: 220), epoch: deleted, in: slots, kv)
        #expect(slots.status.chats == 1)
    }

    @Test func clearReleaseAndLoweringTheCountFreeTheirSpace() throws {
        let (slots, kv) = (Self.slots(4), try FakeChatKV())
        for name in Int32(1)...4 { save(Self.chat(name), in: slots, kv) }
        let full = slots.status.bytes
        slots.setCount(2)
        #expect(slots.status.chats == 2)
        #expect(slots.status.limit == 2)
        #expect(slots.status.bytes == full / 2)
        #expect(slots.slot(tokenIDs: Self.chat(4), images: []) != nil)
        slots.clear()
        #expect(slots.status.bytes == 0)
        save(Self.chat(1), in: slots, kv)
        #expect(slots.status.chats == 1)
        slots.modelReleased()
        #expect(slots.status.chats == 0)
        save(Self.chat(1), in: slots, kv)
        slots.close()
        #expect(slots.status.bytes == 0)
    }

    @Test func aShortChatIsNotWorthASlot() throws {
        let (slots, kv) = (Self.slots(), try FakeChatKV())
        save(Self.chat(1, tokens: 127), in: slots, kv)
        #expect(slots.status.chats == 0)
        save(Self.chat(1, tokens: 128), in: slots, kv)
        #expect(slots.status.chats == 1)
    }

    /// Slot trouble is reported and costs nothing else.
    @Test func aFailedSaveOrAFullDiskKeepsTheSavedChats() throws {
        let (slots, kv) = (Self.slots(), try FakeChatKV())
        save(Self.chat(1), in: slots, kv)
        kv.saveError = POSIXError(.EIO)
        save(Self.chat(2), in: slots, kv)
        #expect(slots.slot(tokenIDs: Self.chat(1), images: []) != nil)
        let full = Self.slots(available: 1 << 30)
        kv.saveError = nil
        save(Self.chat(1), in: full, kv)
        #expect(full.status.chats == 0)
    }

    /// With too little space the app said only that nothing was saved.
    @Test func aSkippedSaveSaysWhyUntilOneGoesThrough() throws {
        let available = Mutex(1 << 30)
        let slots = AppChatSlots(count: 2, volume: {
            KVPrefixSnapshotVolume(fileSystem: "apfs", isLocal: true,
                                   availableBytes: available.withLock { $0 })
        }, log: { _ in })
        let kv = try FakeChatKV()
        save(Self.chat(1, tokens: 20), in: slots, kv)
        #expect(slots.status.problem == nil)
        save(Self.chat(1), in: slots, kv)
        #expect(slots.status.problem == "low-disk")
        save(Self.chat(1, tokens: 20), in: slots, kv)
        #expect(slots.status.problem == "low-disk")
        available.withLock { $0 = 1 << 40 }
        save(Self.chat(1), in: slots, kv)
        #expect(slots.status.problem == nil)
        #expect(slots.status.chats == 1)
    }

    /// The whole session, not only the slots: Off closes them and says so.
    @Test func turningTheSettingOffClosesTheSessionsSlots() async {
        let client = RealInferenceClient()
        await client.setChatSlotCount(4)
        #expect(client.chatSlotStatus.limit == 4)
        await client.setChatSlotCount(0)
        #expect(client.chatSlotStatus == AppChatSlotStatus())
        await client.setChatSlotCount(2)
        #expect(client.chatSlotStatus.limit == 2)
    }
}

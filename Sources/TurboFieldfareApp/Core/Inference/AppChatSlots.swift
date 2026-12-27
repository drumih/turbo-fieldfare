import Foundation
import TurboFieldfare

/// How many recent chats the app keeps on SSD while it is open.
public enum AppChatSlotOption {
    public static let allowedCounts = [0, 2, 4, 8]
    public static let defaultCount = 4

    /// One gigabyte a slot holds a chat of about 40,000 tokens. The limit is for
    /// all slots together, so one longer chat can use the space of several.
    public static func maximumGB(for count: Int) -> Int { max(count, 1) }
}

public struct AppChatSlotStatus: Equatable, Sendable {
    public var chats: Int
    public var limit: Int
    public var bytes: Int
    /// Chats brought back from SSD instead of being processed again.
    public var restores: Int
    /// Set when chats are not being saved. A bounded code.
    public var problem: String?

    public init(chats: Int = 0, limit: Int = 0, bytes: Int = 0,
                restores: Int = 0, problem: String? = nil) {
        self.chats = chats
        self.limit = limit
        self.bytes = bytes
        self.restores = restores
        self.problem = problem
    }
}

/// A client that can keep recent chats on SSD.
public protocol AppChatSlotClient: AnyObject, Sendable {
    var chatSlotStatus: AppChatSlotStatus { get }
    /// Applies to a service that is running and to any started later.
    func setChatSlotCount(_ count: Int) async
    func clearChatSlots() async
    /// Drops what is saved for these epochs, and never saves them again. For a
    /// chat the user deleted.
    func forgetConversations(epochs: Set<UUID>) async
}

/// The chats a session has saved on SSD.
///
/// A chat comes back only when its recorded tokens and its images equal what was
/// saved, so a slot can never answer for a conversation that differs from it.
final class AppChatSlots {
    struct Chat: Equatable {
        let epoch: UUID
        /// Digests of the attached files, in order. The tokens already fix where
        /// each image sits.
        let images: [String]
    }

    private let pool: KVSlotPool<Chat>
    private var forgotten: Set<UUID> = []

    init(count: Int,
         directory: URL = FileManager.default.temporaryDirectory,
         volume: (() throws -> KVPrefixSnapshotVolume)? = nil,
         freeBytesFloor: Int? = nil,
         log: @escaping (String) -> Void = AppChatSlots.logToStandardError) {
        var policy = KVSlotPoolPolicy(
            slots: count, maximumGB: AppChatSlotOption.maximumGB(for: count))
        // Unlike the server's, every chat here is one the user can return to.
        // Only the ones that prefill in a moment are left out.
        policy.minimumTokens = 128
        // The app restores a chat only to send its next message.
        policy.releasesRestoredSlots = true
        if let freeBytesFloor { policy.freeBytesFloor = freeBytesFloor }
        pool = KVSlotPool(policy: policy, directory: directory, volume: volume,
                          describe: { _ in "kind=chat" }, log: log)
        pool.open()
    }

    var status: AppChatSlotStatus {
        let status = pool.status
        return AppChatSlotStatus(
            chats: status.slots, limit: status.slotLimit, bytes: status.bytes,
            restores: status.restores,
            problem: status.state == .on
                ? pool.skipReason : (status.lastError ?? status.state.rawValue))
    }

    func setCount(_ count: Int) {
        pool.setLimits(slots: count, maximumGB: AppChatSlotOption.maximumGB(for: count))
    }

    func close() { pool.close() }
    func clear() { pool.dropAll(reason: "cleared") }
    /// A different model or context makes every saved KV meaningless.
    func modelReleased() { pool.dropAll(reason: "model-released") }
    func releaseUnneeded() { pool.releaseUnneeded() }

    func forget(_ epochs: Set<UUID>) {
        forgotten.formUnion(epochs)
        for slot in pool.slots where epochs.contains(slot.owner.epoch) {
            pool.drop(id: slot.id, reason: "deleted")
        }
    }

    /// The slot holding exactly this conversation. An image without a digest
    /// never matches.
    func slot(tokenIDs: [Int32], images: [String?]) -> Int? {
        pool.slots.last { $0.tokenIDs == tokenIDs && $0.owner.images == images }?.id
    }

    func save(tokenIDs: [Int32], images: [String?], epoch: UUID,
              protecting needed: Int?, kv: any KVSlotSource) {
        let digests = images.compactMap { $0 }
        guard digests.count == images.count, !forgotten.contains(epoch) else { return }
        if let same = slot(tokenIDs: tokenIDs, images: images) {
            pool.touch(id: same)
            return
        }
        pool.save(tokenIDs, owner: Chat(epoch: epoch, images: digests), protecting: needed,
                  supersedes: {
                      tokenIDs.starts(with: $0.tokenIDs) && digests.starts(with: $0.owner.images)
                  }, kv: kv)
    }

    /// False leaves an empty KV and the caller replays the tokens instead.
    func restore(_ id: Int, into kv: any KVSlotSource) throws -> Bool {
        try pool.restore(id: id, into: kv)
    }

    static func logToStandardError(_ line: String) {
        FileHandle.standardError.write(Data("chat slots \(line)\n".utf8))
    }
}

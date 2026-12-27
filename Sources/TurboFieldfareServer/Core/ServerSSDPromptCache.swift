import Foundation
import TurboFieldfare

public typealias ServerSSDPromptCachePolicy = KVSlotPoolPolicy
public typealias ServerSSDPromptCacheStatus = KVSlotPoolStatus

extension KVSlotPoolPolicy {
    public static let allowedServerSlots = 0...16
}

enum ServerSystemPrefixBoundary {
    /// Tokens up to the end of the leading system turns, tool list included.
    ///
    /// Both render paths open with one turn per leading system message, and the
    /// tool template puts the tool list inside the first of them, creating it
    /// when there is no system message. Any prefix of a prompt is a valid KV
    /// prefix, so a turn marker inside system text can only shorten the result.
    static func locate(promptIDs: [Int32],
                       messages: [GFTokenizer.Message],
                       hasTools: Bool,
                       endOfTurnID: Int32) -> Int? {
        let leading = messages.prefix { $0.role == .system || $0.role == .developer }.count
        var remaining = max(leading, hasTools ? 1 : 0)
        guard remaining > 0 else { return nil }
        for (index, id) in promptIDs.enumerated() where id == endOfTurnID {
            remaining -= 1
            if remaining == 0 { return index + 1 }
        }
        return nil
    }
}

/// Saved KV on SSD: system prompts shared between chats, and whole chats that
/// another chat pushed out of memory.
final class ServerSSDPromptCache {
    /// The chat a slot holds, or nil for a shared system prompt.
    private let pool: KVSlotPool<ServerPromptCacheEntry?>

    init(policy: KVSlotPoolPolicy,
         directory: URL = FileManager.default.temporaryDirectory,
         volume: (() throws -> KVPrefixSnapshotVolume)? = nil,
         makeFile: (() throws -> KVPrefixSnapshotFile)? = nil,
         now: @escaping () -> ContinuousClock.Instant = { .now },
         log: @escaping (String) -> Void = ServerLog.ssdPromptCache) {
        pool = KVSlotPool(policy: policy, directory: directory, volume: volume,
                          makeFile: makeFile, now: now,
                          describe: { "kind=\($0 == nil ? "system" : "chat")" }, log: log)
    }

    var statusBox: KVSlotPoolStatusBox { pool.statusBox }
    var status: KVSlotPoolStatus { pool.status }

    func open() { pool.open() }
    func close() { pool.close() }
    func releaseUnneeded() { pool.releaseUnneeded() }

    /// Handles a request the live chat cannot serve: saves the live chat, then
    /// brings back the saved chat this request continues, if there is one.
    ///
    /// `live` and the KV always agree on return: either both hold the restored
    /// chat, or `live` is empty and the caller starts over.
    func swapChat(live: inout ServerPromptCache,
                  promptIDs: [Int32]?,
                  kv: any KVSlotSource,
                  match: (ServerPromptCache) -> ServerPromptCacheMatch) throws -> ServerPromptCacheMatch? {
        guard pool.isOpen else { return nil }
        var wanted: (chat: ServerPromptCacheEntry, id: Int, match: ServerPromptCacheMatch)?
        for slot in pool.slots {
            guard let chat = slot.owner,
                  chat.kvPosition > wanted?.chat.kvPosition ?? 0 else { continue }
            let candidate = match(ServerPromptCache(entry: chat))
            if candidate.missReason == nil { wanted = (chat, slot.id, candidate) }
        }
        if let entry = live.entry, kv.position == entry.kvPosition {
            // What this request is about to restore must survive the save.
            save(entry, protecting: wanted?.id ?? promptIDs.flatMap(longestSystemPrompt)?.id, kv: kv)
        }
        live.invalidate()
        guard let wanted, try pool.restore(id: wanted.id, into: kv) else { return nil }
        live = ServerPromptCache(entry: wanted.chat)
        return wanted.match
    }

    /// Restores the longest saved system prompt `promptIDs` starts with and
    /// returns its length, or zero with the KV left for the caller to reset.
    func restoreSystemPrompt(for promptIDs: [Int32], into kv: any KVSlotSource) throws -> Int {
        guard pool.isOpen, let slot = longestSystemPrompt(promptIDs) else { return 0 }
        return try pool.restore(id: slot.id, into: kv) ? slot.tokenIDs.count : 0
    }

    /// Whether it is worth stopping the prefill at `boundary` to save there.
    func shouldSaveSystemPrompt(boundary: Int, restored: Int, promptCount: Int,
                                kv: any KVSlotSource) -> Bool {
        guard boundary > restored, boundary < promptCount else { return false }
        return pool.canSave(tokenCount: boundary, kv: kv)
    }

    func saveSystemPrompt(_ tokenIDs: [Int32], kv: any KVSlotSource) {
        if let same = pool.slots.first(where: { $0.owner == nil && $0.tokenIDs == tokenIDs }) {
            pool.touch(id: same.id)
            return
        }
        pool.save(tokenIDs, owner: nil, kv: kv)
    }

    private func save(_ entry: ServerPromptCacheEntry, protecting needed: Int?, kv: any KVSlotSource) {
        if let same = pool.slots.first(where: { $0.owner == entry }) {
            pool.touch(id: same.id)
            return
        }
        pool.save(entry.kvBackedTokenIDs, owner: entry, protecting: needed, supersedes: {
            $0.owner != nil && entry.kvBackedTokenIDs.starts(with: $0.tokenIDs)
        }, kv: kv)
    }

    private func longestSystemPrompt(_ promptIDs: [Int32]) -> KVSlotPool<ServerPromptCacheEntry?>.Slot? {
        pool.slots.filter {
            $0.owner == nil && $0.tokenIDs.count < promptIDs.count && promptIDs.starts(with: $0.tokenIDs)
        }.max { $0.tokenIDs.count < $1.tokenIDs.count }
    }
}

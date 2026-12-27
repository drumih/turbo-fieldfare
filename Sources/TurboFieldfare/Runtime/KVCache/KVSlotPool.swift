import Foundation
import Synchronization

public struct KVSlotPoolPolicy: Sendable, Equatable {
    public static let defaultMaximumGB = 4

    public var slots: Int
    public var maximumBytes: Int
    /// Shorter prompts prefill quickly, and refusing them keeps a client's small
    /// side requests, such as session titles, out of the slots.
    public var minimumTokens = 1_024
    public var freeBytesFloor = 10 << 30
    public var idleLimit = Duration.seconds(24 * 60 * 60)
    public var saveFailureLimit = 3
    public var savePause = Duration.seconds(5 * 60)
    /// For a caller whose restored KV always grows before it is saved again: the
    /// slot is then a stale copy, so it goes once restored and never counts
    /// against the limits while its KV is being swapped in.
    public var releasesRestoredSlots = false

    public init(slots: Int, maximumGB: Int = Self.defaultMaximumGB) {
        self.slots = slots
        self.maximumBytes = maximumGB << 30
    }

    /// A stuck disk must not hold a request forever. The rate is far below any
    /// supported Mac's SSD, so only a stall reaches it.
    static func saveDeadline(byteCount: Int) -> Duration {
        .seconds(5) + .milliseconds(byteCount / 200_000)
    }
}

/// Counts and sizes only: this is shown to users and served by `/health`.
public struct KVSlotPoolStatus: Sendable, Equatable, Codable {
    public enum State: String, Sendable, Codable {
        case on
        /// Saves keep failing. Restores still work and saving is retried later.
        case savingPaused = "saving-paused"
        case disabled
        case closed
    }

    public var state = State.on
    public var slots = 0
    public var slotLimit = 0
    public var bytes = 0
    public var byteLimit = 0
    public var saves = 0
    public var restores = 0
    public var restoredTokens = 0
    public var bytesWritten = 0
    /// Why prompts were not saved, by reason.
    public var skipped: [String: Int] = [:]
    public var lastError: String?

    public init() {}

    enum CodingKeys: String, CodingKey {
        case state, slots, bytes, saves, restores, skipped
        case slotLimit = "slot_limit"
        case byteLimit = "byte_limit"
        case restoredTokens = "restored_tokens"
        case bytesWritten = "bytes_written"
        case lastError = "last_error"
    }
}

/// Readable from another thread while the owning actor is generating.
public final class KVSlotPoolStatusBox: Sendable {
    private let storage = Mutex(KVSlotPoolStatus())

    public var value: KVSlotPoolStatus { storage.withLock { $0 } }

    func update(_ change: (inout KVSlotPoolStatus) -> Void) {
        storage.withLock { change(&$0) }
    }
}

/// The KV operations the pool drives, so it is testable without a model.
public protocol KVSlotSource: AnyObject {
    var position: Int { get }
    func prefixByteCount(tokenCount: Int) throws -> Int
    func save(to file: KVPrefixSnapshotFile,
              deadline: ContinuousClock.Instant) throws -> KVPrefixSnapshotReceipt
    /// Leaves an empty KV when it throws.
    func restore(_ receipt: KVPrefixSnapshotReceipt, from file: KVPrefixSnapshotFile) throws
}

/// Saved KV on SSD in a fixed number of slots.
///
/// A new save overwrites the least recently used slot. Nothing here outlives the
/// process: see `KVPrefixSnapshotFile`. Every method is synchronous, so none of
/// them can interleave with another on the owning actor.
///
/// Slot trouble never fails the caller's work. Only a cancellation is thrown.
public final class KVSlotPool<Owner> {
    public struct Slot {
        /// Names the slot in the log; saves are numbered from 1.
        public let id: Int
        public let tokenIDs: [Int32]
        public let owner: Owner
        let file: KVPrefixSnapshotFile
        let receipt: KVPrefixSnapshotReceipt
        var lastUse: ContinuousClock.Instant
        var restores = 0

        public var bytes: Int { receipt.layout.byteCount }
    }

    private var policy: KVSlotPoolPolicy
    private let directory: URL
    private let volume: () throws -> KVPrefixSnapshotVolume
    private let makeFile: () throws -> KVPrefixSnapshotFile
    private let now: () -> ContinuousClock.Instant
    private let describe: (Owner) -> String
    private let log: (String) -> Void
    public let statusBox = KVSlotPoolStatusBox()
    /// Least recently used first.
    public private(set) var slots: [Slot] = []
    public private(set) var isOpen = false
    private var saveFailures = 0
    private var savingPausedUntil: ContinuousClock.Instant?
    private var integrityFailures = 0
    /// Why the latest wanted save was skipped, until one goes through. Short
    /// prompts are never wanted, so they do not count.
    public private(set) var skipReason: String?

    public init(policy: KVSlotPoolPolicy,
                directory: URL = FileManager.default.temporaryDirectory,
                volume: (() throws -> KVPrefixSnapshotVolume)? = nil,
                makeFile: (() throws -> KVPrefixSnapshotFile)? = nil,
                now: @escaping () -> ContinuousClock.Instant = { .now },
                describe: @escaping (Owner) -> String,
                log: @escaping (String) -> Void) {
        self.policy = policy
        self.directory = directory
        self.volume = volume ?? { try KVPrefixSnapshotFile.volume(of: directory) }
        self.makeFile = makeFile ?? { try KVPrefixSnapshotFile.create(in: directory) }
        self.now = now
        self.describe = describe
        self.log = log
        statusBox.update {
            $0.slotLimit = policy.slots
            $0.byteLimit = policy.maximumBytes
        }
    }

    public var status: KVSlotPoolStatus { statusBox.value }

    /// Applies new limits at once, dropping the least recently used slots that
    /// no longer fit.
    public func setLimits(slots count: Int, maximumGB: Int) {
        policy.slots = max(0, count)
        policy.maximumBytes = max(0, maximumGB) << 30
        skipReason = nil
        dropBeyondLimits()
        statusBox.update {
            $0.slotLimit = policy.slots
            $0.byteLimit = policy.maximumBytes
        }
    }

    private func dropBeyondLimits() {
        while !slots.isEmpty,
              slots.count > policy.slots || heldBytes > policy.maximumBytes {
            drop(0, reason: "limit-lowered")
        }
    }

    /// Checks the volume and clears names a crashed process left behind.
    public func open() {
        do {
            let volume = try volume()
            guard volume.isSupported else {
                stop(.disabled, reason: "unsupported-volume")
                return
            }
            isOpen = true
            log("on slots=\(policy.slots) cap=\(policy.maximumBytes) "
                + "free=\(volume.availableBytes) floor=\(policy.freeBytesFloor)")
        } catch {
            fail("open failed", error)
            stop(.disabled, reason: "open-failed")
            return
        }
        do {
            let removed = try KVPrefixSnapshotFile.sweepAbandoned(in: directory)
            if removed > 0 { log("swept files=\(removed)") }
        } catch {
            // The files it could not remove are empty; the pool itself is fine.
            fail("sweep failed", error)
        }
    }

    public func close() {
        let status = self.status
        stop(.closed, reason: "shutdown")
        log("closed slots=\(status.slots) bytes_released=\(status.bytes) "
            + "bytes_written=\(status.bytesWritten)")
    }

    /// Frees slots nobody used for a long time, and slots the disk needs back.
    public func releaseUnneeded(except needed: Int? = nil) {
        let removable = slots.filter { $0.id != needed }
        guard !removable.isEmpty else { return }
        for slot in removable where now() - slot.lastUse >= policy.idleLimit {
            drop(id: slot.id, reason: "idle")
        }
        do {
            var available = try volume().availableBytes
            for slot in removable where available < policy.freeBytesFloor {
                guard slots.contains(where: { $0.id == slot.id }) else { continue }
                available += slot.bytes
                skipReason = "low-disk"
                drop(id: slot.id, reason: "low-disk")
            }
        } catch {
            fail("disk check failed", error)
        }
    }

    public func dropAll(reason: String) {
        while !slots.isEmpty { drop(slots.count - 1, reason: reason) }
    }

    public func drop(id: Int, reason: String) {
        guard let index = slots.firstIndex(where: { $0.id == id }) else { return }
        drop(index, reason: reason)
    }

    /// Counts as a use, for content that is already saved.
    public func touch(id: Int) {
        guard let index = slots.firstIndex(where: { $0.id == id }) else { return }
        markUsed(index)
    }

    public func canSave(tokenCount: Int, protecting needed: Int? = nil,
                        kv: any KVSlotSource) -> Bool {
        admit(tokenCount: tokenCount, protecting: needed, kv: kv) != nil
    }

    /// False when the slot could not be read; the KV is then empty.
    public func restore(id: Int, into kv: any KVSlotSource) throws -> Bool {
        guard let index = slots.firstIndex(where: { $0.id == id }) else { return false }
        do {
            let elapsed = try ContinuousClock().measure {
                try kv.restore(slots[index].receipt, from: slots[index].file)
            }
            slots[index].restores += 1
            let slot = markUsed(index)
            statusBox.update {
                $0.restores += 1
                $0.restoredTokens += slot.tokenIDs.count
            }
            log("restored \(label(slot)) read=\(Self.seconds(elapsed))")
            if policy.releasesRestoredSlots { drop(id: id, reason: "in-use") }
            return true
        } catch is CancellationError {
            // The save made room on the promise that this slot would go.
            dropBeyondLimits()
            throw CancellationError()
        } catch {
            fail("restore failed slot=\(slots[index].id)", error, suffix: " fallback=full-prefill")
            guard error is KVPrefixSnapshotError else {
                // The failure was not the file's, so the saved copy is still good.
                dropBeyondLimits()
                return false
            }
            drop(index, reason: "unreadable")
            if (error as? KVPrefixSnapshotError)?.isIntegrityFailure == true {
                integrityFailures += 1
                if integrityFailures > 1 { stop(.disabled, reason: "integrity") }
            }
            return false
        }
    }

    /// The slots to overwrite for a save of this size, or nil to skip it.
    private func admit(tokenCount: Int, protecting needed: Int?, kv: any KVSlotSource) -> [Int]? {
        guard isOpen else { return nil }
        guard tokenCount >= policy.minimumTokens else { return skip("below-minimum") }
        if let savingPausedUntil, now() < savingPausedUntil { return skip("saving-paused") }
        releaseUnneeded(except: needed)
        do {
            let bytes = try kv.prefixByteCount(tokenCount: tokenCount)
            guard try volume().availableBytes - bytes >= policy.freeBytesFloor else {
                return skip("low-disk")
            }
            var (count, held) = usage(besides: needed)
            var victims: [Int] = []
            for slot in slots where slot.id != needed {
                if count < policy.slots, held + bytes <= policy.maximumBytes { break }
                victims.append(slot.id)
                held -= slot.bytes
                count -= 1
            }
            guard count < policy.slots, held + bytes <= policy.maximumBytes else {
                return skip("no-room")
            }
            skipReason = nil
            return victims
        } catch {
            fail("disk check failed", error)
            return skip("disk-check-failed")
        }
    }

    /// Saves the KV as it stands. `supersedes` names an older slot this one
    /// replaces; `needed` is a slot the caller is about to restore.
    public func save(_ tokenIDs: [Int32], owner: Owner, protecting needed: Int? = nil,
                     supersedes: (Slot) -> Bool = { _ in false }, kv: any KVSlotSource) {
        // A slot whose KV is not exactly its tokens could answer wrongly.
        guard kv.position == tokenIDs.count else {
            _ = skip("position-mismatch")
            return
        }
        guard let victims = admit(tokenCount: tokenIDs.count, protecting: needed, kv: kv) else { return }
        do {
            let started = ContinuousClock.now
            let bytes = try kv.prefixByteCount(tokenCount: tokenIDs.count)
            let file = try makeFile()
            let receipt: KVPrefixSnapshotReceipt
            do {
                receipt = try kv.save(
                    to: file,
                    deadline: started + KVSlotPoolPolicy.saveDeadline(byteCount: bytes))
            } catch {
                file.close()
                throw error
            }
            let elapsed = ContinuousClock.now - started

            // Dropped only now, so a failed save costs nothing already saved. A
            // superseded copy goes first: this one replaces it.
            let older = slots.first { $0.id != needed && supersedes($0) }
            if let older { drop(id: older.id, reason: "superseded") }
            for id in victims {
                let (count, held) = usage(besides: needed)
                guard count >= policy.slots || held + bytes > policy.maximumBytes else { break }
                drop(id: id, reason: "overwritten")
            }
            let slot = Slot(id: status.saves + 1, tokenIDs: tokenIDs, owner: owner,
                            file: file, receipt: receipt, lastUse: now())
            slots.append(slot)
            saveFailures = 0
            savingPausedUntil = nil
            refreshStatus()
            statusBox.update {
                $0.state = .on
                $0.saves += 1
                $0.bytesWritten += slot.bytes
            }
            log("saved \(label(slot)) write=\(Self.seconds(elapsed)) "
                + "slots=\(slots.count)/\(policy.slots) total_bytes=\(heldBytes)")
        } catch {
            fail("save failed", error)
            saveFailures += 1
            if saveFailures >= policy.saveFailureLimit {
                savingPausedUntil = now() + policy.savePause
                statusBox.update { $0.state = .savingPaused }
            }
        }
    }

    private var heldBytes: Int { slots.reduce(0) { $0 + $1.bytes } }

    /// What counts against the limits while `needed` is about to be restored.
    private func usage(besides needed: Int?) -> (count: Int, bytes: Int) {
        let counted = policy.releasesRestoredSlots ? slots.filter { $0.id != needed } : slots
        return (counted.count, counted.reduce(0) { $0 + $1.bytes })
    }

    @discardableResult
    private func markUsed(_ index: Int) -> Slot {
        var slot = slots.remove(at: index)
        slot.lastUse = now()
        slots.append(slot)
        return slot
    }

    private func drop(_ index: Int, reason: String) {
        let slot = slots.remove(at: index)
        slot.file.close()
        refreshStatus()
        log("dropped \(label(slot)) restores=\(slot.restores) reason=\(reason)")
    }

    private func label(_ slot: Slot) -> String {
        "slot=\(slot.id) \(describe(slot.owner)) tokens=\(slot.tokenIDs.count) bytes=\(slot.bytes)"
    }

    private func refreshStatus() {
        let bytes = heldBytes
        let count = slots.count
        statusBox.update {
            $0.bytes = bytes
            $0.slots = count
        }
    }

    private func stop(_ state: KVSlotPoolStatus.State, reason: String) {
        isOpen = false
        dropAll(reason: reason)
        statusBox.update { $0.state = state }
        if state == .disabled { log("disabled reason=\(reason)") }
    }

    private func skip(_ reason: String) -> [Int]? {
        statusBox.update { $0.skipped[reason, default: 0] += 1 }
        // Short prompts are routine, so they are counted without a line each.
        if reason != "below-minimum" {
            skipReason = reason
            log("skipped reason=\(reason)")
        }
        return nil
    }

    private func fail(_ event: String, _ error: any Error, suffix: String = "") {
        let code = (error as? KVPrefixSnapshotError)?.code ?? String(describing: type(of: error))
        statusBox.update { $0.lastError = code }
        log("\(event) reason=\(code) detail=\"\(error)\"\(suffix)")
    }

    private static func seconds(_ duration: Duration) -> String {
        String(format: "%.3fs", duration / .seconds(1))
    }
}

/// The real model behind `KVSlotSource`.
public final class RunnerKVSlotSource: KVSlotSource {
    private let runner: RealForwardRunner

    public init(runner: RealForwardRunner) {
        self.runner = runner
    }

    public var position: Int { runner.continuationPosition }

    public func prefixByteCount(tokenCount: Int) throws -> Int {
        try runner.kvPrefixByteCount(tokenCount: tokenCount)
    }

    public func save(to file: KVPrefixSnapshotFile,
              deadline: ContinuousClock.Instant) throws -> KVPrefixSnapshotReceipt {
        try runner.saveKVPrefix(to: file, deadline: deadline)
    }

    public func restore(_ receipt: KVPrefixSnapshotReceipt, from file: KVPrefixSnapshotFile) throws {
        try runner.restoreKVPrefix(receipt, from: file) { try Task.checkCancellation() }
    }
}

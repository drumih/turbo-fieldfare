import Foundation
import Metal
import Testing
import TinyTitanCore

@testable import Ornith35B4Bit

/// TT-145 step 1: the expert-cache eviction policy, extracted as pure
/// helpers, and the pre-readback lease primitive.
///
/// The eviction selection and its outcome are now static functions of the
/// cache arrays, so the starvation policy is testable without a model: a
/// pinned slot is never a victim, pins shrink the evictable pool, and a
/// shortfall with held pins is named `.starved` — the stale lease must route
/// the layer to the shipped full path, never fail it — while the same
/// shortfall without pins is the plain `.unplaceable` capacity miss. Both are
/// non-`.fits`, so `makeExpertCachePlan` returns nil either way and the
/// caller's fallback stays reachable exactly as shipped.
///
/// The lease tests construct `PreadExpertStreamer` over a synthetic layer
/// file (four 64-byte experts in a temp directory, no install), populate it
/// through the public plan/execute path, and pin through the new primitive.
@Suite("Expert cache eviction policy")
struct ExpertCacheEvictionTests {

    @Test func aPinnedSlotIsNeverSelectedAsAVictim() {
        let victims = PreadExpertStreamer.selectEvictionVictims(
            slotCount: 4,
            reserved: [false, false, false, false],
            slotState: [.resident, .resident, .resident, .resident],
            pins: [0, 1, 0, 2],
            order: { $0 < $1 })
        // Slots 1 and 3 carry pins; only 0 and 2 survive the filter.
        #expect(victims == [0, 2])
    }

    @Test func reservedAndLoadingSlotsAreNeverSelectedAsVictims() {
        let victims = PreadExpertStreamer.selectEvictionVictims(
            slotCount: 4,
            reserved: [false, true, false, false],
            slotState: [.resident, .resident, .loading, .empty],
            pins: [0, 0, 0, 0],
            order: { $0 < $1 })
        #expect(victims == [0, 3])
    }

    @Test func victimsKeepTheCallerOrder() {
        let descending = PreadExpertStreamer.selectEvictionVictims(
            slotCount: 3,
            reserved: [false, false, false],
            slotState: [.resident, .resident, .resident],
            pins: [0, 0, 0],
            order: { $0 > $1 })
        #expect(descending == [2, 1, 0])
        let ascending = PreadExpertStreamer.selectEvictionVictims(
            slotCount: 3,
            reserved: [false, false, false],
            slotState: [.resident, .resident, .resident],
            pins: [0, 0, 0],
            order: { $0 < $1 })
        #expect(ascending == [0, 1, 2])
    }

    @Test func aRequestThatFitsIsNotStarved() {
        #expect(
            PreadExpertStreamer.evictionOutcome(
                candidateMisses: 3, evictable: 3, heldPins: 2) == .fits)
        #expect(
            PreadExpertStreamer.evictionOutcome(
                candidateMisses: 2, evictable: 4, heldPins: 0) == .fits)
    }

    @Test func aShortfallWithHeldPinsIsStarvation() {
        // Same numbers as the next test; the pins alone change the name.
        #expect(
            PreadExpertStreamer.evictionOutcome(
                candidateMisses: 3, evictable: 2, heldPins: 2)
                == .starved(heldPins: 2))
    }

    @Test func theSameShortfallWithoutPinsIsACapacityMiss() {
        #expect(
            PreadExpertStreamer.evictionOutcome(
                candidateMisses: 3, evictable: 2, heldPins: 0)
                == .unplaceable)
    }
}

@Suite("Expert cache pre-readback lease")
struct ExpertCacheLeaseTests {

    private static let expertsPerLayer = 4
    private static let stride = 64

    private static var device: (any MTLDevice)? { MTLCreateSystemDefaultDevice() }

    /// A streamer over a synthetic layer file, with the given experts
    /// resident (one per slot), populated through the public plan/execute
    /// path. Experts outside the list leave their slots empty.
    private func populatedStreamer(
        experts expertsToLoad: [Int] = Array(0..<Self.expertsPerLayer)
    ) throws -> (PreadExpertStreamer, URL) {
        let device = try #require(Self.device)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("tt145-lease-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let file = directory.appendingPathComponent("layer.bin")
        try Data(count: Self.expertsPerLayer * Self.stride).write(to: file)
        let layout = StreamLayout(
            path: file.path,
            streamOffset: 0,
            streamSize: UInt64(Self.expertsPerLayer * Self.stride),
            expertsPerLayer: Self.expertsPerLayer,
            expertStride: UInt64(Self.stride))
        let streamer = try PreadExpertStreamer(
            layout: layout, device: device, slotCount: Self.expertsPerLayer)
        let plan = try streamer.planExpertsCached(experts: expertsToLoad)
        _ = try streamer.executeExpertCachePlan(plan)
        #expect(streamer.residentExperts() == expertsToLoad.sorted())
        return (streamer, directory)
    }

    private func discard(_ directory: URL) {
        try? FileManager.default.removeItem(at: directory)
    }

    @Test(.enabled(if: device != nil))
    func pinSlotsRoundTripsThroughTheLease() throws {
        let (streamer, directory) = try populatedStreamer()
        defer { discard(directory) }
        let entry = streamer.residencyEntry(expert: 0)
        #expect(entry.state == ExpertResidencyEntry.resident)
        let lease = try streamer.pinSlots(
            slots: [Int(entry.slot)],
            generations: [entry.generation],
            experts: [0])
        #expect(streamer.statistics().pinnedSlots == 1)
        lease.release()
        #expect(streamer.statistics().pinnedSlots == 0)
    }

    @Test(.enabled(if: device != nil))
    func pinSlotsRefusesStaleOrInvalidSlots() throws {
        let (streamer, directory) = try populatedStreamer()
        defer { discard(directory) }
        let entry = streamer.residencyEntry(expert: 0)
        let slot = Int(entry.slot)
        // A generation that has moved on is refused.
        #expect(throws: (any Error).self) {
            _ = try streamer.pinSlots(
                slots: [slot], generations: [entry.generation + 1], experts: [0])
        }
        // An expert the slot does not hold is refused.
        #expect(throws: (any Error).self) {
            _ = try streamer.pinSlots(
                slots: [slot], generations: [entry.generation], experts: [1])
        }
        // An out-of-range slot is refused.
        #expect(throws: (any Error).self) {
            _ = try streamer.pinSlots(
                slots: [Self.expertsPerLayer],
                generations: [entry.generation], experts: [0])
        }
        // A list-shape mismatch is refused.
        #expect(throws: (any Error).self) {
            _ = try streamer.pinSlots(
                slots: [slot], generations: [entry.generation, entry.generation], experts: [0])
        }
        // Nothing was pinned by any refused attempt.
        #expect(streamer.statistics().pinnedSlots == 0)
    }

    @Test(.enabled(if: device != nil))
    func pinSlotsRefusesAnEmptySlot() throws {
        let (streamer, directory) = try populatedStreamer(experts: [0, 1])
        defer { discard(directory) }
        let empty = try #require(
            (0..<streamer.slotCount).first { streamer.slotState[$0] == .empty })
        #expect(throws: (any Error).self) {
            _ = try streamer.pinSlots(
                slots: [empty], generations: [streamer.slotGeneration[empty]], experts: [0])
        }
        #expect(streamer.statistics().pinnedSlots == 0)
    }

    @Test(.enabled(if: device != nil))
    func pinPlanBehavesAsThePrimitiveAndRefusesAStalePlan() throws {
        let (streamer, directory) = try populatedStreamer()
        defer { discard(directory) }
        // The wrapper pins through the primitive: same count, same release.
        let plan = try streamer.planExpertsCached(experts: [0])
        let slot = plan.assignedSlots[0]
        let lease = try streamer.pin(plan)
        #expect(streamer.slotPinCount[slot] == 1)
        lease.release()
        #expect(streamer.slotPinCount[slot] == 0)

        // A plan whose slot has since been re-planned (generation moved) is
        // refused: the lease is the pin-generation guard.
        let stalePlan = try streamer.planExpertsCached(experts: [0])
        let others = Set(
            (0..<Self.expertsPerLayer).filter { $0 != stalePlan.assignedSlots[0] })
        _ = try streamer.planExpertsCached(experts: [4], avoidingSlots: others)
        #expect(throws: (any Error).self) { _ = try streamer.pin(stalePlan) }
        #expect(streamer.statistics().pinnedSlots == 0)
    }

    @Test(.enabled(if: device != nil))
    func pinRefusesAnIncompletePlan() throws {
        let (streamer, directory) = try populatedStreamer()
        defer { discard(directory) }
        let plan = ExpertCachePlan(
            experts: [0, 1], assignedSlots: [0], assignedGenerations: [1],
            misses: [], hits: 2)
        #expect(throws: (any Error).self) { _ = try streamer.pin(plan) }
        #expect(streamer.statistics().pinnedSlots == 0)
    }
}

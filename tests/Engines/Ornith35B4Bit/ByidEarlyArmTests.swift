import Foundation
import Metal
import Testing
import TinyTitanCore

@testable import Ornith35B4Bit

/// TT-145 step 2: the `byid-early` decode arm.
///
/// These tests cover what is reachable without a model: the arm's handoff from
/// the environment through the plugin's runtime plan, the fail-closed
/// classification guard (agreement passes, any disagreement refuses the early
/// path — the shipped flow then runs, so a refusal can never surface a wrong
/// value), and the cache primitives the early commit leans on: the
/// pin-and-freeze address table (the stale-plan lease) and the
/// reservation-time residency publication for the GPU-ordered staging route,
/// including its generation-matched failure reset. The kernel's numerics are
/// pinned separately by `MoEPhase1ProbeTests` (byid == full, byte-identical).
@Suite("Byid-early arm handoff")
struct ByidEarlyHandoffTests {

    @Test func theEnvironmentArmReachesThePlannedRuntime() throws {
        let parsed = try RuntimeDecodeExpertExecution.environmentValue(
            ["TINYTITAN_DECODE_EXPERT_EXECUTION": "byid-early"])
        #expect(parsed == .byidEarly)
        let planned = try RuntimeConfiguration(
            forceLogitsHead: true, decodeExpertExecution: .byidEarly)
        let resolved = try Ornith35B4BitPlugin.runnerRuntime(from: planned)
        #expect(resolved.decodeExpertExecution == .byidEarly)
    }

    @Test func theDefaultArmStaysHitFixup() throws {
        #expect(try RuntimeDecodeExpertExecution.environmentValue([:]) == .hitFixup)
    }

    @Test func anUnknownArmIsRefused() {
        #expect(throws: (any Error).self) {
            _ = try RuntimeDecodeExpertExecution.environmentValue(
                ["TINYTITAN_DECODE_EXPERT_EXECUTION": "byid-too-early"])
        }
    }
}

@Suite("Byid-early fail-closed guard")
struct ByidEarlyGuardTests {

    @Test func agreementPassesRegardlessOfOrder() {
        #expect(RealForwardRunner.byidEarlyGuardPasses(gpuMisses: [], planMisses: []))
        #expect(
            RealForwardRunner.byidEarlyGuardPasses(
                gpuMisses: [3, 1], planMisses: [1, 3]))
    }

    @Test func disagreementFiresClosed() {
        // A plan hit the GPU classified as a miss (the device table cannot
        // see it) refuses.
        #expect(!RealForwardRunner.byidEarlyGuardPasses(gpuMisses: [2], planMisses: []))
        // A plan miss the GPU classified as a hit refuses.
        #expect(!RealForwardRunner.byidEarlyGuardPasses(gpuMisses: [], planMisses: [1]))
        // Partial overlap refuses.
        #expect(
            !RealForwardRunner.byidEarlyGuardPasses(
                gpuMisses: [0, 1], planMisses: [0, 2]))
    }
}

@Suite("Byid-early cache primitives")
struct ByidEarlyCacheTests {

    private static let expertsPerLayer = 4
    private static let stride = 64
    private static let tableEntries = 256

    private static var device: (any MTLDevice)? { MTLCreateSystemDefaultDevice() }

    private func populatedStreamer(
        experts expertsToLoad: [Int]
    ) throws -> (PreadExpertStreamer, URL) {
        let device = try #require(Self.device)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("tt145-byid-\(UUID().uuidString)", isDirectory: true)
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
    func theFrozenTableMapsResidentExpertsAndDummiesTheRest() throws {
        let (streamer, directory) = try populatedStreamer(experts: [0, 2])
        defer { discard(directory) }
        let device = try #require(Self.device)
        guard
            let table = device.makeBuffer(
                length: Self.tableEntries * MemoryLayout<UInt64>.stride,
                options: .storageModeShared),
            let dummy = device.makeBuffer(length: 64, options: .storageModeShared)
        else {
            Issue.record("scratch buffers unavailable")
            return
        }
        let (lease, buffers) = try streamer.pinAndFreezeAddressTable(
            into: table, dummyAddress: dummy.gpuAddress,
            tableEntries: Self.tableEntries)
        let entries = table.contents().bindMemory(
            to: UInt64.self, capacity: Self.tableEntries)
        let slot0 = Int(streamer.residencyEntry(expert: 0).slot)
        let slot2 = Int(streamer.residencyEntry(expert: 2).slot)
        #expect(UInt64(streamer.slotBuffers[slot0].gpuAddress) == entries[0])
        #expect(UInt64(streamer.slotBuffers[slot2].gpuAddress) == entries[2])
        // Experts that are not resident read the dummy.
        #expect(entries[1] == dummy.gpuAddress)
        #expect(entries[3] == dummy.gpuAddress)
        #expect(buffers.count == 2)
        // The stale-plan lease covers the frozen slots.
        #expect(streamer.statistics().pinnedSlots == 2)
        lease.release()
        #expect(streamer.statistics().pinnedSlots == 0)
    }

    @Test(.enabled(if: device != nil))
    func theEarlyLeaseStarvesAMixedPlanUntilReleased() throws {
        let (streamer, directory) = try populatedStreamer(
            experts: Array(0..<Self.expertsPerLayer))
        defer { discard(directory) }
        guard
            let table = Self.device?.makeBuffer(
                length: Self.tableEntries * MemoryLayout<UInt64>.stride,
                options: .storageModeShared)
        else {
            Issue.record("scratch buffer unavailable")
            return
        }
        // Pin every resident slot, the way the early commit does.
        let (lease, _) = try streamer.pinAndFreezeAddressTable(
            into: table, dummyAddress: 0, tableEntries: Self.tableEntries)
        // A plan that needs a fresh placement starves against the held pins —
        // which is exactly why the runner releases the lease before the
        // fallback fetch.
        #expect(throws: (any Error).self) {
            _ = try streamer.planExpertsCached(experts: [Self.expertsPerLayer])
        }
        lease.release()
        let plan = try streamer.planExpertsCached(experts: [Self.expertsPerLayer])
        #expect(plan.misses.count == 1)
    }

    @Test(.enabled(if: device != nil))
    func reservationPublicationFollowsTheStagedRouteOnly() throws {
        let (streamer, directory) = try populatedStreamer(experts: [0, 1])
        defer { discard(directory) }
        // Expert 2 is a miss: reserved into a slot, still loading.
        let plan = try streamer.planExpertsCached(experts: [0, 2])
        #expect(plan.misses == [1])
        let missSlot = plan.assignedSlots[1]

        // The CPU/MTLIO routes keep finalize-time publication.
        streamer.publishPlanMissesResidentAtReservation(
            plan, stagedGPUOrdered: false)
        #expect(streamer.slotState[missSlot] == .loading)
        #expect(
            streamer.residencyEntry(expert: 2).state == ExpertResidencyEntry.loading)

        // The GPU-ordered staging route publishes at reservation-commit time:
        // slot state and the device table both turn resident.
        streamer.publishPlanMissesResidentAtReservation(plan, stagedGPUOrdered: true)
        #expect(streamer.slotState[missSlot] == .resident)
        #expect(
            streamer.residencyEntry(expert: 2).state == ExpertResidencyEntry.resident)
        #expect(streamer.residencyEntry(expert: 2).slot == UInt32(missSlot))

        // The failure reset accepts the early-published resident state: the
        // generation+expert match proves the slot still holds this plan's
        // expert, so a failed staging transfer clears it.
        streamer.finishPlanExecution(plan, succeeded: false, elapsedNanos: 0)
        #expect(streamer.slotState[missSlot] == .empty)
        #expect(
            streamer.residencyEntry(expert: 2).state == ExpertResidencyEntry.empty)
    }
}

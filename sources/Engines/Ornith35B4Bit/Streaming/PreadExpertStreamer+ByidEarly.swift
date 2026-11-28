import Foundation
import Metal
import TinyTitanCore

// TT-145 step 2: the `byid-early` decode arm's cache-side primitives.
//
// The arm commits routed phase 1 through the expert-id-addressed kernel before
// the router readback. The kernel reads a per-layer frozen address table (one
// device address per expert id), so the cache must supply, atomically: every
// currently-resident slot pinned against the readback-driven planning, and the
// table built from exactly those slots. The resident set as of the freeze is
// the only "plan" that exists before a fresh one can be made from the
// readback — the stale plan the lease covers.
//
// The second primitive is the redesign's one deliberate publication-order
// change: a plan whose miss bytes will land through the GPU-ordered staging
// blit publishes those slots resident at reservation-commit time instead of at
// the staging finalize, so the NEXT layer's freeze, classification and plan
// see them consistently — and their bytes are FIFO-ordered before any reader
// on the same queue. The shipped path keeps finalize-time publication; this
// runs only behind the `byid-early` arm.

extension PreadExpertStreamer {

    /// Pins every currently-resident slot and freezes the expert-id →
    /// device-address table from the same state.
    ///
    /// The pin goes through `pinSlots` (the TT-145 step-1 primitive): the
    /// returned lease is the pin-generation guard, so the fresh plan made from
    /// the readback cannot evict or refill a slot the in-flight byid kernel
    /// reads. Non-resident experts get `dummyAddress` — the kernel then reads
    /// a harmless bounded blob and the fallback flow's kernels overwrite the
    /// act slots before phase 2 (FIFO).
    ///
    /// Returns the lease and the slot buffers the table's addresses point
    /// into, for the dispatch's `useResource` registration.
    func pinAndFreezeAddressTable(
        into table: MTLBuffer,
        dummyAddress: UInt64,
        tableEntries: Int
    ) throws -> (lease: ExpertCacheLease, slotBuffers: [MTLBuffer]) {
        precondition(
            table.length >= tableEntries * MemoryLayout<UInt64>.stride,
            "the byid address table must hold \(tableEntries) entries")
        // Pin first, then freeze: after `pinSlots` returns, no planner can
        // touch the pinned slots, and the only concurrent mutators (the I/O
        // completion callbacks) move loading slots — never the resident ones
        // being pinned — so the frozen snapshot cannot go stale under the
        // lease.
        var pinnedSlots: [Int] = []
        var pinnedGenerations: [UInt64] = []
        var pinnedExperts: [Int] = []
        var buffers: [MTLBuffer] = []
        cacheLock.lock()
        let entries = table.contents()
            .bindMemory(to: UInt64.self, capacity: tableEntries)
        for entry in 0..<tableEntries { entries[entry] = dummyAddress }
        for slot in 0..<slotCount
        where slotState[slot] == .resident && slotExpert[slot] >= 0 {
            let expert = slotExpert[slot]
            guard expert < tableEntries else { continue }
            entries[expert] = UInt64(slotBuffers[slot].gpuAddress) + slotBufferOffsets[slot]
            pinnedSlots.append(slot)
            pinnedGenerations.append(slotGeneration[slot])
            pinnedExperts.append(expert)
            buffers.append(slotBuffers[slot])
        }
        cacheLock.unlock()
        let lease = try pinSlots(
            slots: pinnedSlots, generations: pinnedGenerations, experts: pinnedExperts)
        return (lease, buffers)
    }

    /// Whether this streamer's event-driven miss reads land through the
    /// GPU-ordered staging blit (the route whose bytes are FIFO-ordered on the
    /// compute queue behind the command that declares the event wait). Only
    /// that route may publish residency at reservation time; the CPU and MTLIO
    /// routes complete asynchronously and keep finalize-time publication.
    var gpuOrderedStagingForEventDrivenReads: Bool {
        metalReader != nil && ransResources == nil && compressedFrames == nil
    }

    /// TT-145 step 2's authorized publication-order change: publish the plan's
    /// miss slots RESIDENT at reservation-commit time, when those bytes will
    /// land through the GPU-ordered staging blit. The blit itself stays
    /// encoded in the layer's routed command buffer (shipped position); the
    /// finalize at the drain still runs and re-publishes idempotently, so the
    /// shipped relative order of every publication step is kept.
    ///
    /// Only the `byid-early` arm calls this. On the failure paths the slots
    /// reset through `finishPlanExecution(succeeded: false)` /
    /// `failStagedMetalPlan`, whose generation-matched guard accepts the
    /// early-published resident state.
    func publishPlanMissesResidentAtReservation(
        _ plan: ExpertCachePlan,
        stagedGPUOrdered: Bool
    ) {
        guard stagedGPUOrdered, !plan.misses.isEmpty else { return }
        cacheLock.lock()
        defer { cacheLock.unlock() }
        for index in plan.misses {
            let slot = plan.assignedSlots[index]
            guard slot >= 0, slot < slotCount,
                slotGeneration[slot] == plan.assignedGenerations[index],
                slotState[slot] == .loading
            else { continue }
            slotState[slot] = .resident
            publishResidencyUnlocked(
                expert: plan.experts[index],
                slot: slot,
                state: ExpertResidencyEntry.resident,
                generation: plan.assignedGenerations[index])
        }
    }
}

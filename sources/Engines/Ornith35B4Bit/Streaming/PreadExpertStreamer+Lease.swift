import Foundation
import TinyTitanCore

// The expert-cache pin/lease primitives (TT-145 step 1).
//
// The lease is the pin-generation guard: a pinned slot cannot be selected as
// an eviction victim (`PreadExpertStreamer+Plan.swift`'s victim filter is
// `slotPinCount[$0] == 0`), so a committed command buffer's slot readers are
// protected against the readback-driven planning that follows — eviction,
// refill and re-assignment all move or bump the generation first. Split out of
// `PreadExpertStreamer+Residency.swift` (2026-11-28) under the 500-line-per-
// file rule as pure code motion: same bodies, no behaviour change.
extension PreadExpertStreamer {

    /// Pins a plan's slots against eviction until the returned lease releases.
    ///
    /// A thin wrapper over `pinSlots(slots:generations:experts:)`: the plan
    /// shape is what most callers hold, the raw primitive is what the TT-145
    /// redesign needs. Validation and lease construction are identical.
    func pin(_ plan: ExpertCachePlan) throws -> ExpertCacheLease {
        guard plan.assignedSlots.count == plan.experts.count,
            plan.assignedGenerations.count == plan.experts.count
        else {
            throw ModelError.internalInconsistency(
                detail: "cannot pin an incomplete expert-cache plan")
        }
        return try pinSlots(
            slots: plan.assignedSlots,
            generations: plan.assignedGenerations,
            experts: plan.experts)
    }

    /// Pins raw slots+generations to a lease without a plan object.
    ///
    /// TT-145 step 1. The lease is taken post-readback today
    /// (`ModelExpertIO.swift`, `streamer.pin(plan.cachePlan)`), but the decode
    /// redesign commits phase 1 *before* the router readback, against the
    /// stale plan's slots — so the lease must be taken before a fresh plan
    /// exists. This is `pin(_ plan:)`'s validation on raw lists — slot in
    /// range, generation matches, expert matches, slot not empty, counts
    /// incremented only after every entry validated — so a committed command
    /// buffer's readers are covered by the pin-generation guard and a
    /// readback-driven eviction cannot mutate a slot an in-flight phase-1
    /// reads.
    func pinSlots(
        slots: [Int],
        generations: [UInt64],
        experts: [Int]
    ) throws -> ExpertCacheLease {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        guard slots.count == generations.count, slots.count == experts.count else {
            throw ModelError.internalInconsistency(
                detail: "cannot pin mismatched slot, generation and expert lists")
        }
        for index in slots.indices {
            let slot = slots[index]
            guard slot >= 0, slot < slotCount,
                slotGeneration[slot] == generations[index],
                slotExpert[slot] == experts[index],
                slotState[slot] != .empty
            else {
                throw ModelError.internalInconsistency(
                    detail: "expert-cache plan became stale before GPU pin")
            }
        }
        for slot in slots { slotPinCount[slot] &+= 1 }
        return ExpertCacheLease(
            streamer: self,
            slots: slots,
            generations: generations)
    }

    func unpin(slots: [Int], generations: [UInt64]) {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        for (slot, generation) in zip(slots, generations)
        where slot >= 0 && slot < slotCount && slotGeneration[slot] == generation {
            precondition(slotPinCount[slot] > 0, "expert-cache slot pin underflow")
            slotPinCount[slot] -= 1
        }
    }
}

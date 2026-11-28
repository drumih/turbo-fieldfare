import Foundation
import Metal
import TinyTitanCore

// TT-145 step 2: the `byid-early` decode arm (TINYTITAN_DECODE_EXPERT_EXECUTION
// = byid-early; default OFF — the shipped `hit-fixup` path is untouched).
//
// The arm commits routed phase 1 through `moe_phase1_gate_up_act_u16load_byid`
// BEFORE the router readback — same queue, FIFO after `tailCB`, so the ids the
// router writes and the residency classification the tail encodes are settled
// when the kernel runs — and, on an all-hit layer whose plan agrees with that
// classification, lets the routed command buffer carry phase 2 only. It is the
// numerics-transparent re-attempt of the schedule `3afb0eba` rejected, and it
// differs from it in exactly the three ways the redesign names:
//
//   1. Pin-first. The early commit is preceded by a lease that pins every slot
//      the frozen address table references (the resident set as of the freeze
//      is the only "plan" that exists before the readback), so the
//      readback-driven planning cannot evict or refill a slot an in-flight
//      kernel reads. The shipped-path lease then covers the routed command
//      buffer itself.
//   2. Publication at reservation. A plan whose miss bytes land through the
//      GPU-ordered staging blit publishes those slots resident at reservation-
//      commit time (see `PreadExpertStreamer+ByidEarly.swift`) — the one
//      deliberate publication-order change the plan authorizes — so the NEXT
//      layer's freeze, classification and plan see them consistently. Every
//      other publication (residency table, active-slot buffers, staging
//      finalize, the pending-command drain) keeps the shipped relative order.
//   3. No in-flight argument-buffer rewrite. The early dispatch binds the
//      frozen per-layer address table; `reusableRoutedArgBuffer` is only
//      re-encoded at the routed command buffer, exactly as shipped.
//
// The early acts are consumed only when the plan is all-hit AND the fail-closed
// classification guard (the GPU miss set must equal the plan's) passes. Any
// mixed plan, starved plan or guard refusal holds the layer on the shipped
// flow verbatim: the shipped kernels overwrite every early act (FIFO), and the
// early lease is released before the fallback fetch so the pins cannot starve
// it. A refusal is therefore fail-closed — the shipped computation runs —
// never a wrong value.

/// Runner-wide scratch for the byid-early arm: one frozen address table per
/// layer (allocated lazily, when the streamer is open) and the dummy blob the
/// table points non-resident experts at. Mutated only by the decode task,
/// which the forward-step gate serializes.
final class ByidEarlyRunnerState {
    /// The expert-id width the kernel addresses; mirrors
    /// `kMoEBlobTableEntries` in moe.metal through `MoE.byidBlobTableEntries`.
    static let tableEntries = MoE.byidBlobTableEntries

    private var tables: [MTLBuffer?] = []
    private var dummy: MTLBuffer?
    /// Diagnostics: layers that took the early path, layers the fail-closed
    /// guard refused, and layers held on the shipped path for any other reason
    /// (mixed plan, starved plan, nothing resident).
    var earlyLayers: UInt64 = 0
    var guardRefusals: UInt64 = 0
    var fallbackLayers: UInt64 = 0

    func addressTableScratch(
        layer: Int, device: any MTLDevice, expertStrideBytes: Int
    ) throws -> (table: MTLBuffer, dummy: MTLBuffer) {
        if layer < tables.count, let table = tables[layer], let dummy {
            return (table, dummy)
        }
        guard
            let table = device.makeBuffer(
                length: Self.tableEntries * MemoryLayout<UInt64>.stride,
                options: .storageModeShared),
            let dummy = device.makeBuffer(
                length: max(1, expertStrideBytes), options: .storageModeShared)
        else {
            throw MetalError.noDevice
        }
        // Shared buffers are zero-initialized: the dummy reads as zeros, a
        // harmless bounded blob whose act slots the fallback flow overwrites.
        while tables.count <= layer { tables.append(nil) }
        tables[layer] = table
        self.dummy = dummy
        return (table, dummy)
    }
}

/// One early commit: the command buffer, the lease that covers the slots the
/// frozen table references, and single-release ownership. The lease moves to
/// the pending routed command when the early path is taken and is released
/// immediately on every fallback, so the pins can never starve the fallback's
/// own planning.
final class ByidEarlyCommit {
    let cb: MTLCommandBuffer
    private let lease: RoutedExpertLease
    private var leaseReleased = false

    init(cb: MTLCommandBuffer, lease: RoutedExpertLease) {
        self.cb = cb
        self.lease = lease
    }

    func releaseLeaseOnce() {
        guard !leaseReleased else { return }
        leaseReleased = true
        lease.release()
    }

    /// Moves lease ownership into the pending routed command; the drain's
    /// defer releases it there.
    func takeLeaseForPending() -> RoutedExpertLease {
        leaseReleased = true
        return lease
    }
}

extension RealForwardRunner {

    /// Commits routed phase 1 for layer `L` through the byid kernel before the
    /// router readback. Returns nil when the arm cannot serve this layer — the
    /// caller then runs the shipped flow verbatim.
    ///
    /// Order matters and is deliberate: pin first (`pinSlots` covers the stale
    /// plan's slots — the resident set), then freeze the table, then commit.
    /// The commit is FIFO after `tailCB`, so the router's ids and the tail's
    /// residency classification are settled on the GPU before the kernel runs,
    /// without a host readback in between.
    func encodeByidEarlyPhase1(layer L: Int) throws -> ByidEarlyCommit? {
        guard decodeExpertExecution == .byidEarly,
            moe.phase1ByidPSO != nil,
            cfg.numExperts > 0,
            cfg.numExperts <= ByidEarlyRunnerState.tableEntries
        else { return nil }
        let stride = try model.routedExpertByteStride(layer: L)
        let (table, dummy) = try byidEarlyState.addressTableScratch(
            layer: L, device: ctx.device, expertStrideBytes: stride)
        let pinned = try model.pinAndFreezeByidEarlyAddressTable(
            layer: L, into: table, dummyAddress: dummy.gpuAddress,
            tableEntries: ByidEarlyRunnerState.tableEntries)
        if pinned.slotBuffers.isEmpty {
            // Nothing resident: the early dispatch would read the dummy for
            // every rank, so there is nothing to gain and a fallback is free.
            pinned.lease.release()
            return nil
        }
        guard let cb = ctx.queue.makeCommandBuffer() else {
            pinned.lease.release()
            throw ModelError.residentBufferWrapFailed
        }
        try moe.encodeRoutedPersistentPhase1Byid(
            commandBuffer: cb,
            blobTable: table,
            referencedSlotBuffers: pinned.slotBuffers,
            dummyBuffer: dummy,
            routedOffsets: try model.routedExpertOffsets(layer: L),
            expertIds: outIndices,
            x: routedX,
            acts: moeActs,
            d: UInt32(cfg.hiddenSize),
            f: UInt32(cfg.moeIntermediateSize),
            topK: UInt32(cfg.topKExperts))
        cb.commit()
        return ByidEarlyCommit(cb: cb, lease: pinned.lease)
    }

    /// The fail-closed classification check for the early path: the GPU
    /// residency classification (encoded into `tailCB`, reading the residency
    /// table as the early kernel's frozen table saw it) and the host plan must
    /// agree on which top-k ranks are misses. Any disagreement refuses the
    /// early path; the shipped flow then runs and its kernels overwrite every
    /// early act, so a refusal can never surface a wrong value.
    func byidEarlyGuardPasses(plan: RoutedExpertFetchPlan) -> Bool {
        let missCount = min(
            Int(residencyMissCount.contents().load(as: UInt32.self)),
            cfg.topKExperts)
        let pointer = residencyMissPositions.contents()
            .bindMemory(to: UInt32.self, capacity: cfg.topKExperts)
        let gpuMisses = (0..<missCount).map { Int(pointer[$0]) }
        return Self.byidEarlyGuardPasses(gpuMisses: gpuMisses, planMisses: plan.misses)
    }

    /// The guard's comparison, pure for the fail-closed test.
    static func byidEarlyGuardPasses(gpuMisses: [Int], planMisses: [Int]) -> Bool {
        gpuMisses.sorted() == planMisses.sorted()
    }
}

import Metal
import Testing

@testable import TinyTitanBench
@testable import TinyTitanCore

/// The bench's phase-1 arm now reports a real activation buffer.
///
/// The original arm wrote zeros (`acts_fnv` was FNV-1a over 8,192 zero bytes,
/// `0xbcc31dc5`) while the same kernel and layout produced non-zero output in a
/// test. The probe path reuses the proven sequence, so this pins that the arm
/// measures work rather than a no-op (AUD-0122).
@Suite struct MoEPhase1ProbeTests {
    @Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil))
    func theArmWritesANonZeroActivationBuffer() throws {
        let context = try MetalContext()
        let result = try TinyTitanBench.runPhase1Probe(iterations: 1, context: context)
        #expect(result.actsFNV != 0xbcc3_1dc5, "the arm hashed the all-zero buffer")
        #expect(result.bytes == 8_388_608)
        #expect(result.seconds > 0)
    }

    /// The expert-id addressed phase-1 kernel is the enabler for encoding the
    /// routed command buffer before the router readback: its blob comes from a
    /// fixed per-expert address table instead of the token's slot rank. It must
    /// be arithmetically the shipped kernel, so both arms are run over the same
    /// synthetic experts and their activation hashes compared.
    @Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil))
    func theExpertIDTableGivesTheShippedKernelsActivations() throws {
        let context = try MetalContext()
        let shipped = try TinyTitanBench.runPhase1Probe(iterations: 1, context: context)
        let byID = try TinyTitanBench.runPhase1Probe(
            iterations: 1, context: context,
            kernel: "moe_phase1_gate_up_act_u16load_byid", byExpertID: true)
        #expect(byID.actsFNV != 0xbcc3_1dc5, "the by-id arm hashed the all-zero buffer")
        #expect(byID.actsFNV == shipped.actsFNV, "the by-id arm changed the arithmetic")
        #expect(byID.bytes == shipped.bytes)
    }

    /// TT-145 evidence: the shipped decode's mixed hit/miss layers compute
    /// phase 1 with the SUBSET kernel (device-x loads) while all-hit layers
    /// use the FULL kernel (threadgroup-staged x). The two variants must be
    /// arithmetically identical for the byid-early schedule to be
    /// numerics-neutral — this test runs both over the same synthetic experts.
    @Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil))
    func theSubsetVariantMatchesTheFullKernel() throws {
        let context = try MetalContext()
        let full = try TinyTitanBench.runPhase1Probe(iterations: 1, context: context)
        let subset = try TinyTitanBench.runPhase1Probe(
            iterations: 1, context: context,
            kernel: "moe_phase1_gate_up_act_subset_u16load", bySubset: true)
        #expect(subset.actsFNV != 0xbcc3_1dc5, "the subset arm hashed the all-zero buffer")
        #expect(subset.actsFNV == full.actsFNV, "the subset variant changed the arithmetic")
    }
}

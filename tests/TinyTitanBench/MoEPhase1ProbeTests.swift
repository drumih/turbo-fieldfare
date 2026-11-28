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
}

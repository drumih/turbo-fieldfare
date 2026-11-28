import Metal
import Testing

@testable import TinyTitanCore

/// The routed-MoE phase-1 kernel, driven directly with one synthetic expert.
///
/// This is the harness setup `TinyTitanBench` uses, reduced to one blob and one
/// launch. The bench's kernel reads a non-null `RoutedBlobs` pointer and gets
/// zeros; the argument-buffer primitive itself is pinned by
/// `MetalPointerArgumentTests`, so this isolates the harness's blob/offset
/// layout (AUD-0122).
@Suite struct MoEPhaseOneKernelTests {
    private struct Offsets {
        var gateW: UInt32
        var gateS: UInt32
        var gateB: UInt32
        var upW: UInt32
        var upS: UInt32
        var upB: UInt32
        var downW: UInt32
        var downS: UInt32
        var downB: UInt32
    }

    @Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil))
    func oneExpertProducesNonZeroActivations() throws {
        let D: UInt32 = 2048
        let F: UInt32 = 512
        let topK: UInt32 = 8
        let context = try MetalContext()
        let device = context.device
        let pipeline = try context.pipeline(
            "moe_phase1_gate_up_act_u16load", constants: [],
            maxTotalThreadsPerThreadgroup: 512)

        // Per-blob layout, as the bench builds it: gate_W, gate_s, gate_b,
        // up_W, up_s, up_b, down_W, down_s, down_b.
        let rowBytes = Int(D) / 2
        let fD2 = Int(F) * rowBytes
        let groups = Int(F) * (Int(D) / 64) * 2
        let gateW: UInt32 = 0
        let gateS = UInt32(fD2)
        let gateB = gateS + UInt32(groups)
        let upW = gateB + UInt32(groups)
        let upS = upW + UInt32(fD2)
        let upB = upS + UInt32(groups)
        let downW = upB + UInt32(groups)
        let downS = downW + UInt32(fD2)
        let downB = downS + UInt32(groups)
        let blobBytes = Int(downB) + groups

        let blob = try #require(
            device.makeBuffer(length: blobBytes, options: .storageModeShared))
        memset(blob.contents(), 0x11, blobBytes)
        for off in [Int(gateS), Int(gateB), Int(upS), Int(upB), Int(downS), Int(downB)] {
            memset(blob.contents().advanced(by: off), 0x3C, groups)
        }

        var blobs: [MTLBuffer] = []
        for i in 0..<Int(topK) {
            let each = try #require(
                device.makeBuffer(length: blobBytes, options: .storageModeShared))
            memset(each.contents(), Int32(0x11 + i), blobBytes)
            for off in [Int(gateS), Int(gateB), Int(upS), Int(upB), Int(downS), Int(downB)] {
                memset(each.contents().advanced(by: off), 0x3C, groups)
            }
            blobs.append(each)
        }
        guard
            let function = context.library.makeFunction(
                name: "moe_phase1_gate_up_act_u16load")
        else { Issue.record("missing phase1 function"); return }
        let encoder = function.makeArgumentEncoder(bufferIndex: 0)
        let arguments = try #require(
            device.makeBuffer(length: encoder.encodedLength, options: .storageModeShared))
        encoder.setArgumentBuffer(arguments, offset: 0)
        for (index, buffer) in blobs.enumerated() {
            encoder.setBuffer(buffer, offset: 0, index: index)
        }

        let x = try #require(device.makeBuffer(length: Int(D) * 2, options: .storageModeShared))
        let xp = x.contents().assumingMemoryBound(to: UInt16.self)
        for i in 0..<Int(D) {
            xp[i] = Float16(Float(i + 1) * 0.001).bitPattern
        }
        let acts = try #require(
            device.makeBuffer(length: Int(topK) * Int(F) * 2, options: .storageModeShared))
        let io = try #require(device.makeBuffer(length: 4, options: .storageModeShared))
        io.contents().storeBytes(of: UInt32(0), as: UInt32.self)

        var offsets = Offsets(
            gateW: gateW, gateS: gateS, gateB: gateB, upW: upW, upS: upS, upB: upB,
            downW: downW, downS: downS, downB: downB)
        var d = D
        var f = F
        var k = topK

        let cb = try #require(context.queue.makeCommandBuffer())
        let compute = try #require(cb.makeComputeCommandEncoder())
        compute.setComputePipelineState(pipeline)
        compute.setBuffer(arguments, offset: 0, index: 0)
        compute.setBytes(&offsets, length: MemoryLayout<Offsets>.stride, index: 1)
        compute.setBuffer(x, offset: 0, index: 2)
        compute.setBuffer(acts, offset: 0, index: 3)
        compute.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 4)
        compute.setBytes(&f, length: MemoryLayout<UInt32>.size, index: 5)
        compute.setBytes(&k, length: MemoryLayout<UInt32>.size, index: 6)
        compute.setBuffer(io, offset: 0, index: 7)
        for buffer in blobs { compute.useResource(buffer, usage: .read) }
        compute.dispatchThreadgroups(
            MTLSize(width: Int(topK * F) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        compute.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        #expect(cb.error == nil)
        let values = acts.contents().assumingMemoryBound(to: UInt16.self)
        #expect(values[0] != 0, "phase-1 wrote a zero activation")
    }
}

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

        let capturePipeline = try context.pipeline(
            "moe_phase1_gate_up_act_u16load",
            constants: [MetalFunctionConstant(index: 7, value: .bool(true))],
            maxTotalThreadsPerThreadgroup: 512)
        let captureActs = try #require(
            device.makeBuffer(length: acts.length, options: .storageModeShared))
        let rawGate = try #require(
            device.makeBuffer(
                length: Int(topK * F) * MemoryLayout<Float>.stride,
                options: .storageModeShared))
        let rawUp = try #require(
            device.makeBuffer(length: rawGate.length, options: .storageModeShared))
        memset(captureActs.contents(), 0, captureActs.length)
        memset(rawGate.contents(), 0, rawGate.length)
        memset(rawUp.contents(), 0, rawUp.length)
        let captureCB = try #require(context.queue.makeCommandBuffer())
        let capture = try #require(captureCB.makeComputeCommandEncoder())
        capture.setComputePipelineState(capturePipeline)
        capture.setBuffer(arguments, offset: 0, index: 0)
        capture.setBytes(&offsets, length: MemoryLayout<Offsets>.stride, index: 1)
        capture.setBuffer(x, offset: 0, index: 2)
        capture.setBuffer(captureActs, offset: 0, index: 3)
        capture.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 4)
        capture.setBytes(&f, length: MemoryLayout<UInt32>.size, index: 5)
        capture.setBytes(&k, length: MemoryLayout<UInt32>.size, index: 6)
        capture.setBuffer(io, offset: 0, index: 7)
        capture.setBuffer(rawGate, offset: 0, index: 8)
        capture.setBuffer(rawUp, offset: 0, index: 9)
        for buffer in blobs { capture.useResource(buffer, usage: .read) }
        capture.dispatchThreadgroups(
            MTLSize(width: Int(topK * F) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        capture.endEncoding()
        captureCB.commit()
        captureCB.waitUntilCompleted()

        #expect(captureCB.error == nil)
        #expect(rawGate.contents().load(as: Float.self) != 0)
        #expect(rawUp.contents().load(as: Float.self) != 0)
        #expect(
            Data(bytes: captureActs.contents(), count: captureActs.length)
                == Data(bytes: acts.contents(), count: acts.length))
        let expectedGate = Data(bytes: rawGate.contents(), count: rawGate.length)
        let expectedUp = Data(bytes: rawUp.contents(), count: rawUp.length)

        let subsetPipeline = try context.pipeline(
            "moe_phase1_gate_up_act_subset_u16load",
            constants: [MetalFunctionConstant(index: 7, value: .bool(true))],
            maxTotalThreadsPerThreadgroup: 512)
        let subsetActs = try #require(
            device.makeBuffer(length: acts.length, options: .storageModeShared))
        let activeSlots = try #require(
            device.makeBuffer(
                length: Int(topK) * MemoryLayout<UInt32>.stride,
                options: .storageModeShared))
        let slotPointer = activeSlots.contents().bindMemory(
            to: UInt32.self, capacity: Int(topK))
        for slot in 0..<Int(topK) { slotPointer[slot] = UInt32(slot) }
        var activeCount = topK
        let subsetCB = try #require(context.queue.makeCommandBuffer())
        let subset = try #require(subsetCB.makeComputeCommandEncoder())
        subset.setComputePipelineState(subsetPipeline)
        subset.setBuffer(arguments, offset: 0, index: 0)
        subset.setBytes(&offsets, length: MemoryLayout<Offsets>.stride, index: 1)
        subset.setBuffer(x, offset: 0, index: 2)
        subset.setBuffer(subsetActs, offset: 0, index: 3)
        subset.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 4)
        subset.setBytes(&f, length: MemoryLayout<UInt32>.size, index: 5)
        subset.setBytes(&k, length: MemoryLayout<UInt32>.size, index: 6)
        subset.setBuffer(activeSlots, offset: 0, index: 7)
        subset.setBytes(&activeCount, length: MemoryLayout<UInt32>.size, index: 8)
        subset.setBuffer(io, offset: 0, index: 9)
        subset.setBuffer(rawGate, offset: 0, index: 10)
        subset.setBuffer(rawUp, offset: 0, index: 11)
        for buffer in blobs { subset.useResource(buffer, usage: .read) }
        subset.dispatchThreadgroups(
            MTLSize(width: Int(topK * F) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        subset.endEncoding()
        subsetCB.commit()
        subsetCB.waitUntilCompleted()

        #expect(subsetCB.error == nil)
        #expect(Data(bytes: rawGate.contents(), count: rawGate.length) == expectedGate)
        #expect(Data(bytes: rawUp.contents(), count: rawUp.length) == expectedUp)
        #expect(
            Data(bytes: subsetActs.contents(), count: subsetActs.length)
                == Data(bytes: acts.contents(), count: acts.length))
    }
}

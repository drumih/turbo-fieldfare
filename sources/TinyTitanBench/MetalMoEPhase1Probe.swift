import Foundation
import Metal
import TinyTitanCore

// A phase-1 arm that reuses the exact sequence `MoEPhaseOneKernelTests` proves
// works: one blob per routed slot, the same offsets, the function's own
// argument encoder and the declared `io_status` buffer. The original arm in
// `runMoE` produced an all-zero activation buffer despite identical inputs; this
// path is the reference until the two are reconciled (AUD-0122).

extension TinyTitanBench {
    struct Phase1ProbeResult {
        let bytes: UInt64
        let seconds: Double
        let actsFNV: UInt32
    }

    private struct ProbeOffsets {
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

    /// lint:allow-long the probe is one straight-line setup-and-dispatch
    /// sequence: buffers, encoder, one dispatch, one hash. Splitting it would
    /// only thread the same locals through new signatures.
    static func runPhase1Probe(
        iterations: Int,
        context: MetalContext,
        kernel: String = "moe_phase1_gate_up_act_u16load",
        rowsPerThreadgroup: Int = 16,
        threadsPerThreadgroup: Int = 512,
        byExpertID: Bool = false,
        bySubset: Bool = false
    ) throws -> Phase1ProbeResult {
        let D: UInt32 = 2048
        let F: UInt32 = 512
        let topK: UInt32 = 8
        let device = context.device
        // The production shape, as the engine specializes it: D/F/top-k as
        // function constants, SwiGLU (Ornith is Qwen 3.6), and no event gate.
        let constants: [MetalFunctionConstant] = [
            MetalFunctionConstant(index: 0, value: .uint32(D)),
            MetalFunctionConstant(index: 1, value: .uint32(F)),
            MetalFunctionConstant(index: 2, value: .uint32(topK)),
            MetalFunctionConstant(index: 3, value: .bool(true)),
            MetalFunctionConstant(index: 4, value: .bool(true)),
            MetalFunctionConstant(index: 6, value: .bool(false)),
        ]
        let pipeline = try context.pipeline(
            kernel, constants: constants,
            maxTotalThreadsPerThreadgroup: threadsPerThreadgroup)

        func makeBuffer(_ bytes: Int, _ value: UInt8) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared)
            else {
                throw BenchHarnessError.metalObjectUnavailable("buffer of \(bytes) bytes")
            }
            memset(buffer.contents(), Int32(value), bytes)
            return buffer
        }

        let rowBytes = Int(D) / 2
        let fD2 = Int(F) * rowBytes
        let groups = Int(F) * (Int(D) / 64) * 2
        let gateS = UInt32(fD2)
        let gateB = gateS + UInt32(groups)
        let upW = gateB + UInt32(groups)
        let upS = upW + UInt32(fD2)
        let upB = upS + UInt32(groups)
        let downW = upB + UInt32(groups)
        let downS = downW + UInt32(fD2)
        let downB = downS + UInt32(groups)
        let blobBytes = Int(downB) + groups

        var blobs: [MTLBuffer] = []
        for i in 0..<Int(topK) {
            let blob = try makeBuffer(blobBytes, UInt8(0x11 + i))
            for off in [Int(gateS), Int(gateB), Int(upS), Int(upB), Int(downS), Int(downB)] {
                memset(blob.contents().advanced(by: off), 0x3C, groups)
            }
            blobs.append(blob)
        }

        guard
            let function = context.library.makeFunction(
                name: "moe_phase1_gate_up_act_u16load")
        else {
            throw BenchHarnessError.badConfiguration("missing phase1 function")
        }
        let encoder = function.makeArgumentEncoder(bufferIndex: 0)
        let arguments = try makeBuffer(encoder.encodedLength, 0)
        encoder.setArgumentBuffer(arguments, offset: 0)
        if byExpertID {
            for (index, blob) in blobs.enumerated() {
                encoder.setBuffer(blob, offset: 0, index: index)
            }
        } else {
            for (index, blob) in blobs.enumerated() {
                encoder.setBuffer(blob, offset: 0, index: index)
            }
        }

        let x = try makeBuffer(Int(D) * 2, 0)
        let xp = x.contents().assumingMemoryBound(to: UInt16.self)
        for i in 0..<Int(D) { xp[i] = Float16(Float(i + 1) * 0.001).bitPattern }
        let acts = try makeBuffer(Int(topK) * Int(F) * 2, 0)
        let io = try makeBuffer(MemoryLayout<UInt32>.size, 0)

        var offsets = ProbeOffsets(
            gateW: 0, gateS: gateS, gateB: gateB, upW: upW, upS: upS, upB: upB,
            downW: downW, downS: downS, downB: downB)
        var d = D
        var f = F
        var k = topK

        let cb = try requireCommandBuffer(context.queue)
        guard let compute = cb.makeComputeCommandEncoder() else {
            throw BenchHarnessError.metalObjectUnavailable("compute encoder")
        }
        compute.setComputePipelineState(pipeline)
        if bySubset {
            // The subset kernel (device-x loads) over ALL slots, against the
            // full kernel's (threadgroup-staged x) dispatch on the same blobs:
            // the two shipped x-load variants, one activation hash apart.
            let active = try makeBuffer(Int(topK) * MemoryLayout<UInt32>.stride, 0)
            let ap = active.contents().assumingMemoryBound(to: UInt32.self)
            for rank in 0..<Int(topK) { ap[rank] = UInt32(rank) }
            var count: UInt32 = topK
            compute.setBuffer(arguments, offset: 0, index: 0)
            compute.setBytes(&offsets, length: MemoryLayout<ProbeOffsets>.stride, index: 1)
            compute.setBuffer(x, offset: 0, index: 2)
            compute.setBuffer(acts, offset: 0, index: 3)
            compute.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 4)
            compute.setBytes(&f, length: MemoryLayout<UInt32>.size, index: 5)
            compute.setBytes(&k, length: MemoryLayout<UInt32>.size, index: 6)
            compute.setBuffer(active, offset: 0, index: 7)
            compute.setBytes(&count, length: MemoryLayout<UInt32>.size, index: 8)
            compute.setBuffer(io, offset: 0, index: 9)
        } else if byExpertID {
            // 256 device addresses, one per expert id: what the direct-mapped
            // cache keeps resident.
            let table = try makeBuffer(256 * MemoryLayout<UInt64>.stride, 0)
            let entries = table.contents().assumingMemoryBound(to: UInt64.self)
            for expert in 0..<256 {
                entries[expert] = blobs[expert % blobs.count].gpuAddress
            }
            let ids = try makeBuffer(Int(topK) * MemoryLayout<UInt32>.stride, 0)
            let idp = ids.contents().assumingMemoryBound(to: UInt32.self)
            for rank in 0..<Int(topK) { idp[rank] = UInt32(rank) }
            compute.setBuffer(table, offset: 0, index: 0)
            compute.setBytes(&offsets, length: MemoryLayout<ProbeOffsets>.stride, index: 1)
            compute.setBuffer(ids, offset: 0, index: 2)
            compute.useResource(table, usage: .read)
            compute.setBuffer(x, offset: 0, index: 3)
            compute.setBuffer(acts, offset: 0, index: 4)
            compute.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 5)
            compute.setBytes(&f, length: MemoryLayout<UInt32>.size, index: 6)
            compute.setBytes(&k, length: MemoryLayout<UInt32>.size, index: 7)
            compute.setBuffer(io, offset: 0, index: 8)
        } else {
            compute.setBuffer(arguments, offset: 0, index: 0)
            compute.setBytes(&offsets, length: MemoryLayout<ProbeOffsets>.stride, index: 1)
            compute.setBuffer(x, offset: 0, index: 2)
            compute.setBuffer(acts, offset: 0, index: 3)
            compute.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 4)
            compute.setBytes(&f, length: MemoryLayout<UInt32>.size, index: 5)
            compute.setBytes(&k, length: MemoryLayout<UInt32>.size, index: 6)
            compute.setBuffer(io, offset: 0, index: 7)
        }
        for blob in blobs { compute.useResource(blob, usage: .read) }
        for _ in 0..<iterations {
            compute.dispatchThreadgroups(
                MTLSize(
                    width: (Int(topK * F) + rowsPerThreadgroup - 1) / rowsPerThreadgroup,
                    height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(
                    width: threadsPerThreadgroup, height: 1, depth: 1))
        }
        compute.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error {
            throw BenchHarnessError.badConfiguration("phase1: \(error)")
        }

        var hash: UInt32 = 0x811c_9dc5
        let pointer = acts.contents().assumingMemoryBound(to: UInt8.self)
        for i in 0..<min(acts.length, 8192) {
            hash ^= UInt32(pointer[i])
            hash &*= 0x0100_0193
        }
        return Phase1ProbeResult(
            bytes: UInt64(Int(topK) * 2 * Int(F) * Int(D) / 2),
            seconds: cb.gpuEndTime - cb.gpuStartTime,
            actsFNV: hash)
    }
}

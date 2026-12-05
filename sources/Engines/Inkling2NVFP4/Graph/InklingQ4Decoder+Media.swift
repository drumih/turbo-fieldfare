import Foundation
import Metal
import TinyTitanCore

extension InklingQ4Decoder {
    func injectMediaEmbeddingsIfNeeded(
        _ media: MediaEmbeddings?, chunkStart: Int, into slab: Int
    ) throws -> MTLComputeCommandEncoder {
        guard let media, !media.isEmpty else { return try currentEncoder }
        guard let (buffer, encoder) = segment else {
            throw MetalError.invalidState("no command buffer open")
        }
        encoder.endEncoding()
        let slabBase = slab * state.slabFloats * MemoryLayout<Float>.stride
        for block in media.blocks {
            guard block.hiddenSize == hidden else {
                throw MetalError.invalidState(
                    "media rows are \(block.hiddenSize)-wide, the model hidden is \(hidden)")
            }
            guard let slice = block.overlap(chunkStart: chunkStart, tokenCount: tokens) else {
                continue
            }
            let start = slice.sourceRow * block.hiddenSize
            let count = slice.count * hidden
            let bytes = count * MemoryLayout<Float>.stride
            let staging = block.rows.withUnsafeBufferPointer { ptr -> MTLBuffer? in
                guard let base = ptr.baseAddress else { return nil }
                return context.device.makeBuffer(
                    bytes: base.advanced(by: start), length: bytes, options: .storageModeShared)
            }
            guard let staging, let blit = buffer.makeBlitCommandEncoder() else {
                throw MetalError.commandEncoderFailed
            }
            blit.copy(
                from: staging, sourceOffset: 0, to: state.pool,
                destinationOffset:
                    slabBase + slice.destinationRow * hidden * MemoryLayout<Float>.stride,
                size: bytes)
            blit.endEncoding()
        }
        guard let next = buffer.makeComputeCommandEncoder(dispatchType: .concurrent) else {
            throw MetalError.commandEncoderFailed
        }
        segment = (buffer, next)
        return next
    }
}

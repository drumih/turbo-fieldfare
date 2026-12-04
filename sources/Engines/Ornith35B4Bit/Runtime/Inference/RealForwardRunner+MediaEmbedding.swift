import Foundation
import Metal
import TinyTitanCore

/// Writes a request's projected media rows over the token embeddings of one
/// prefill chunk.
///
/// The row matrices are float32 because the vision tower computes in float32;
/// the text residual is float16. The conversion is done once per chunk into a
/// shared staging buffer and then blitted, so the GPU sees the same ordering as
/// the embedding lookup and no CPU/GPU race exists: the staging bytes are
/// written before the command buffer is committed, and Metal retains the buffer
/// until it completes.
extension RealForwardRunner {
    func encodeMediaEmbeddingRows(
        commandBuffer cb: MTLCommandBuffer, media: MediaEmbeddings,
        chunkStart: Int, tokenCount: Int, target: MTLBuffer, dim: Int
    ) throws {
        for block in media.blocks {
            guard block.hiddenSize == dim else {
                throw PrefillError.chunkedUnsupported(
                    "media rows are \(block.hiddenSize)-wide, the model hidden is \(dim)")
            }
            guard
                let slice = block.overlap(
                    chunkStart: chunkStart, tokenCount: tokenCount)
            else { continue }
            var half = [Float16](repeating: 0, count: slice.count * dim)
            for row in 0..<slice.count {
                let source = (slice.sourceRow + row) * block.hiddenSize
                let destination = row * dim
                for column in 0..<dim {
                    half[destination + column] = Float16(block.rows[source + column])
                }
            }
            let bytes = half.count * MemoryLayout<Float16>.stride
            let staging = half.withUnsafeBytes { raw -> MTLBuffer? in
                guard let base = raw.baseAddress else { return nil }
                return ctx.device.makeBuffer(
                    bytes: base, length: bytes, options: .storageModeShared)
            }
            guard let staging else { throw ModelError.residentBufferWrapFailed }
            staging.label = "prefill.mediaEmbeddings"
            guard let blit = cb.makeBlitCommandEncoder() else {
                throw ModelError.residentBufferWrapFailed
            }
            blit.copy(
                from: staging, sourceOffset: 0, to: target,
                destinationOffset: slice.destinationRow * dim * MemoryLayout<Float16>.stride,
                size: bytes)
            blit.endEncoding()
        }
    }
}

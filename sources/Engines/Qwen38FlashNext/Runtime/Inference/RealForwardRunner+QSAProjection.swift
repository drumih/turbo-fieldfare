import Metal
import TinyTitanCore

extension RealForwardRunner {
    func encodeQSAPrefillScores(
        indexer: QSAIndexer,
        commandBuffer: MTLCommandBuffer,
        blockInput: MTLBuffer,
        weights: QSAIndexer.Weights,
        layer: Int,
        startPosition: Int,
        tokens: Int,
        eps: Float
    ) throws {
        try indexer.encodeScoresPrefill(
            commandBuffer: commandBuffer, blockInput: blockInput,
            weights: weights, layer: layer,
            startPosition: startPosition, tokens: tokens, eps: eps,
            project: { cb, view, x, y, rows, columns, count in
                // A promoted projection uses the decode-order BF16 GEMV per row.
                if view.dtype == 1 {
                    let half = MemoryLayout<Float16>.stride
                    for row in 0..<count {
                        try self.bf16Projection.encode(
                            commandBuffer: cb,
                            weights: view.buffer, weightsOffset: Int(view.offset),
                            x: x, xOffset: row * columns * half,
                            y: y, yOffset: row * rows * half,
                            m: UInt32(rows), n: UInt32(columns))
                    }
                    return
                }
                try self.prefillQMM.encode(
                    commandBuffer: cb,
                    weights: view.buffer,
                    weightsOffset: Int(view.offset),
                    scales: view.buffer,
                    scalesOffset: Int(view.scaleOffset),
                    biases: view.buffer,
                    biasesOffset: Int(view.biasOffset),
                    x: x, y: y,
                    t: count, n: rows, k: columns)
            })
    }
}

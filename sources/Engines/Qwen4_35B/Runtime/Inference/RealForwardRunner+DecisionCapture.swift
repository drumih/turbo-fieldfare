import Foundation
import Metal
import TinyTitanCore

extension RealForwardRunner {
    func captureDecodeRouter(layer: Int, position: Int) throws {
        guard let capture = activationCapture else { return }
        let k = cfg.topKExperts
        let expertCount = cfg.numExperts
        guard outIndices.length >= k * MemoryLayout<UInt32>.stride,
            outWeights.length >= k * MemoryLayout<Float16>.stride,
            moe.routerLogits.length >= expertCount * MemoryLayout<Float>.stride
        else {
            throw GoldenCaptureError.missingCaptureData(
                "decode router buffers at layer \(layer), position \(position)")
        }
        let ids = Array(
            UnsafeBufferPointer(
                start: outIndices.contents().bindMemory(to: UInt32.self, capacity: k),
                count: k))
        let weights = Array(
            UnsafeBufferPointer(
                start: outWeights.contents().bindMemory(to: Float16.self, capacity: k),
                count: k))
        let logits = Array(
            UnsafeBufferPointer(
                start: moe.routerLogits.contents().bindMemory(
                    to: Float.self, capacity: expertCount),
                count: expertCount))
        try capture.captureRouter(
            layer: layer, position: position, expertIDs: ids,
            weights: weights, logits: logits)
    }

    func capturePrefillRouters(
        layer: Int, startPosition: Int, rows: Int,
        scratch: PrefillChunkScratchBuffers
    ) throws {
        guard let capture = activationCapture else { return }
        let k = cfg.topKExperts
        let expertCount = cfg.numExperts
        guard scratch.routeIDs.length >= rows * k * MemoryLayout<UInt32>.stride,
            scratch.routeWeights.length >= rows * k * MemoryLayout<Float16>.stride,
            scratch.routeLogits.length >= rows * expertCount * MemoryLayout<Float>.stride
        else {
            throw GoldenCaptureError.missingCaptureData(
                "prefill router buffers at layer \(layer), start position \(startPosition)")
        }
        let ids = scratch.routeIDs.contents().bindMemory(
            to: UInt32.self, capacity: rows * k)
        let weights = scratch.routeWeights.contents().bindMemory(
            to: Float16.self, capacity: rows * k)
        let logits = scratch.routeLogits.contents().bindMemory(
            to: Float.self, capacity: rows * expertCount)
        for row in 0..<rows {
            let routeBase = row * k
            let logitBase = row * expertCount
            try capture.captureRouter(
                layer: layer, position: startPosition + row,
                expertIDs: (0..<k).map { ids[routeBase + $0] },
                weights: (0..<k).map { weights[routeBase + $0] },
                logits: (0..<expertCount).map { logits[logitBase + $0] })
        }
    }
}

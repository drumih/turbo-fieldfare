import Foundation
import Metal
import TinyTitanCore

struct PrefillCaptureRow: Equatable {
    let row: Int
    let position: Int
}

enum ActivationDumpSnapshot {
    static func encode(
        name: String,
        buffer: MTLBuffer,
        count: Int,
        position: Int,
        offset: Int,
        commandBuffer: MTLCommandBuffer,
        device: MTLDevice
    ) throws -> PendingActivationDump {
        let bytes = count * MemoryLayout<Float16>.stride
        guard offset >= 0, bytes >= 0, offset + bytes <= buffer.length else {
            throw ModelError.internalInconsistency(
                detail: "activation capture \(name) exceeds its source buffer")
        }
        guard let staging = device.makeBuffer(length: bytes, options: .storageModeShared),
            let blit = commandBuffer.makeBlitCommandEncoder()
        else {
            throw MetalError.commandEncoderFailed
        }
        blit.copy(
            from: buffer, sourceOffset: offset,
            to: staging, destinationOffset: 0, size: bytes)
        blit.endEncoding()
        return PendingActivationDump(
            name: name, buffer: staging, count: count, position: position)
    }
}

extension RealForwardRunner {
    static func prefillCaptureRows(
        startPosition: Int,
        tokenCount: Int,
        positions: ActivationDumpPositionSet
    ) -> [PrefillCaptureRow] {
        (0..<tokenCount).compactMap { row in
            let position = startPosition + row
            return positions.contains(position)
                ? PrefillCaptureRow(row: row, position: position) : nil
        }
    }

    static func prefillDetailCaptureRows(
        layer: Int,
        layerLimit: Int,
        startPosition: Int,
        tokenCount: Int,
        positions: ActivationDumpPositionSet
    ) -> [PrefillCaptureRow] {
        guard layer <= layerLimit else { return [] }
        return prefillCaptureRows(
            startPosition: startPosition, tokenCount: tokenCount, positions: positions)
    }

    func snapshotPrefillRows(
        _ name: String,
        _ buffer: MTLBuffer,
        width: Int,
        startPosition: Int,
        tokenCount: Int,
        commandBuffer: MTLCommandBuffer
    ) throws {
        for capture in Self.prefillCaptureRows(
            startPosition: startPosition, tokenCount: tokenCount,
            positions: activationDumpPositions)
        {
            pendingDumps.append(
                try ActivationDumpSnapshot.encode(
                    name: name, buffer: buffer, count: width, position: capture.position,
                    offset: capture.row * width * MemoryLayout<Float16>.stride,
                    commandBuffer: commandBuffer, device: ctx.device))
        }
    }

    func snapshotPrefillDetailRows(
        _ name: String,
        _ buffer: MTLBuffer,
        width: Int,
        layer: Int,
        startPosition: Int,
        tokenCount: Int,
        commandBuffer: MTLCommandBuffer
    ) throws {
        for capture in Self.prefillDetailCaptureRows(
            layer: layer, layerLimit: dumpLayerLimit,
            startPosition: startPosition, tokenCount: tokenCount,
            positions: activationDumpPositions)
        {
            pendingDumps.append(
                try ActivationDumpSnapshot.encode(
                    name: name, buffer: buffer, count: width, position: capture.position,
                    offset: capture.row * width * MemoryLayout<Float16>.stride,
                    commandBuffer: commandBuffer, device: ctx.device))
        }
    }

    func dumpPrefillDetailRows(
        _ name: String,
        _ buffer: MTLBuffer,
        width: Int,
        layer: Int,
        startPosition: Int,
        tokenCount: Int
    ) throws {
        for capture in Self.prefillDetailCaptureRows(
            layer: layer, layerLimit: dumpLayerLimit,
            startPosition: startPosition, tokenCount: tokenCount,
            positions: activationDumpPositions)
        {
            try dumpActivationPrivate(
                name, buffer, count: width, position: capture.position,
                offset: capture.row * width * MemoryLayout<Float16>.stride)
        }
    }

    func dumpPrefillAttentionCaptures(
        layer: Int,
        scratch: PrefillChunkScratchBuffers,
        startPosition: Int,
        tokenCount: Int
    ) throws {
        try flushDeferredDumps()
        try dumpPrefillDetailRows(
            "L\(layer)_attn_in", scratch.normed, width: cfg.hiddenSize,
            layer: layer, startPosition: startPosition, tokenCount: tokenCount)
        try dumpPrefillDetailRows(
            "L\(layer)_attn_out", scratch.h1, width: cfg.hiddenSize,
            layer: layer, startPosition: startPosition, tokenCount: tokenCount)
        try dumpPrefillDetailRows(
            "L\(layer)_hidden_post_attn", scratch.hidden, width: residualWidth,
            layer: layer, startPosition: startPosition, tokenCount: tokenCount)
        try dumpPrefillDetailRows(
            "L\(layer)_mlp_in", scratch.routedX, width: cfg.hiddenSize,
            layer: layer, startPosition: startPosition, tokenCount: tokenCount)
    }

    func dumpPrefillMLPOutput(
        layer: Int,
        scratch: PrefillChunkScratchBuffers,
        startPosition: Int,
        tokenCount: Int
    ) throws {
        guard cfg.numExperts > 0 else { return }
        try dumpPrefillDetailRows(
            "L\(layer)_mlp_out", scratch.h2, width: cfg.hiddenSize,
            layer: layer, startPosition: startPosition, tokenCount: tokenCount)
    }

    func snapshotPrefillPLEInput(
        layer: Int,
        ple: PLEBlock,
        hidden: MTLBuffer,
        startPosition: Int,
        tokenCount: Int,
        commandBuffer: MTLCommandBuffer
    ) throws {
        try snapshotPrefillDetailRows(
            "L\(layer)_ple_pre", hidden, width: residualWidth,
            layer: layer, startPosition: startPosition, tokenCount: tokenCount,
            commandBuffer: commandBuffer)
        try snapshotPrefillDetailRows(
            "ple_embedding", ple.embedding, width: ple.embedDim,
            layer: layer, startPosition: startPosition, tokenCount: tokenCount,
            commandBuffer: commandBuffer)
    }

    func snapshotPrefillPLEOutputs(
        layer: Int,
        ple: PLEBlock,
        startPosition: Int,
        tokenCount: Int,
        commandBuffer: MTLCommandBuffer
    ) throws {
        let wide = residualWidth
        let stages = [
            ("ple_key", ple.keyBuf, wide),
            ("ple_value", ple.valueBuf, cfg.hiddenSize),
            ("ple_key_normed", ple.keyNormed, wide),
            ("ple_query", ple.queryNormed, wide),
            ("ple_score", ple.scoreBuf, ple.streams),
            ("ple_gate", ple.gateBuf, ple.streams),
            ("ple_gated", ple.gatedBuf, wide),
            ("ple_conv", ple.convOut, wide),
        ]
        for (name, buffer, width) in stages {
            try snapshotPrefillDetailRows(
                name, buffer, width: width, layer: layer,
                startPosition: startPosition, tokenCount: tokenCount,
                commandBuffer: commandBuffer)
        }
    }
}

import Foundation
import Metal
import TinyTitanCore

struct PendingActivationDump {
    let name: String
    let buffer: MTLBuffer
    let count: Int
    let position: Int
    var offset: Int = 0
}

/// Opt-in, fail-hard parity output. No allocation, synchronization or file I/O
/// occurs unless `TINYTITAN_ACT_DUMP` names a directory.
extension RealForwardRunner {
    var dumpLayerLimit: Int { Self.dumpLayerLimitSetting }

    static func shouldCaptureCompletedDecodeLayer(_ layer: Int, layerLimit: Int) -> Bool {
        layer >= 0 && layer <= layerLimit
    }

    static func finalDecodeCaptureLayer(layerCount: Int, layerLimit: Int) -> Int? {
        guard layerCount > 0 else { return nil }
        let layer = layerCount - 1
        return shouldCaptureCompletedDecodeLayer(layer, layerLimit: layerLimit) ? layer : nil
    }

    static let dumpLayerLimitSetting: Int =
        ProcessInfo.processInfo.environment["TINYTITAN_ACT_DUMP_LAYER_LIMIT"]
        .flatMap { Int($0) } ?? 3

    func activationDumpActive(position: Int) -> Bool {
        activationDumpDirectory != nil && activationDumpPositions.contains(position)
    }

    func activationDumpDirectory(position: Int) throws -> URL? {
        guard activationDumpActive(position: position), let root = activationDumpDirectory else {
            return nil
        }
        let directory = root.appendingPathComponent("pos\(position)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    func dumpActivationToken(_ token: Int32, position: Int) throws {
        if let activationCapture {
            try activationCapture.recordToken(token, position: position)
            return
        }
        guard let directory = try activationDumpDirectory(position: position) else { return }
        try "\(token)\n".write(
            to: directory.appendingPathComponent("token.txt"),
            atomically: true, encoding: .utf8)
    }

    func dumpActivationPrivate(
        _ name: String,
        _ buffer: MTLBuffer,
        count: Int,
        position: Int,
        offset: Int = 0
    ) throws {
        guard try activationDumpDirectory(position: position) != nil else { return }
        let bytes = count * MemoryLayout<Float16>.stride
        guard offset >= 0, bytes >= 0, offset + bytes <= buffer.length else {
            throw ModelError.internalInconsistency(
                detail: "activation capture \(name) exceeds its source buffer")
        }
        guard
            let staging = ctx.device.makeBuffer(
                length: bytes, options: .storageModeShared)
        else {
            throw MetalError.bufferAllocationFailed("activation capture staging")
        }
        guard let cb = ctx.queue.makeCommandBuffer(),
            let blit = cb.makeBlitCommandEncoder()
        else {
            throw MetalError.commandEncoderFailed
        }
        blit.copy(
            from: buffer, sourceOffset: offset,
            to: staging, destinationOffset: 0, size: bytes)
        blit.endEncoding()
        cb.commit()
        try waitForCompletion(cb)
        try dumpActivation(name, staging, count: count, position: position)
    }

    func dumpActivationDeferred(
        _ name: String,
        _ buffer: MTLBuffer,
        count: Int,
        position: Int,
        offset: Int = 0
    ) throws {
        guard try activationDumpDirectory(position: position) != nil else { return }
        pendingDumps.append(
            PendingActivationDump(
                name: name, buffer: buffer,
                count: count, position: position,
                offset: offset))
    }

    func flushDeferredDumps() throws {
        guard !pendingDumps.isEmpty else { return }
        let pending = pendingDumps
        pendingDumps.removeAll(keepingCapacity: true)
        for dump in pending {
            try dumpActivationPrivate(
                dump.name, dump.buffer, count: dump.count,
                position: dump.position, offset: dump.offset)
        }
    }

    func dumpActivation(
        _ name: String,
        _ buffer: MTLBuffer,
        count: Int,
        position: Int,
        offset: Int = 0,
        after commandBuffer: MTLCommandBuffer? = nil
    ) throws {
        guard let directory = try activationDumpDirectory(position: position) else { return }
        if let commandBuffer { try waitForCompletion(commandBuffer) }
        let bytes = count * MemoryLayout<Float16>.stride
        guard offset >= 0, bytes >= 0, offset + bytes <= buffer.length else {
            throw ModelError.internalInconsistency(
                detail: "activation capture \(name) needs \(offset + bytes) bytes; "
                    + "the buffer holds \(buffer.length)")
        }
        let data = Data(bytes: buffer.contents().advanced(by: offset), count: bytes)
        if let activationCapture {
            try activationCapture.write(
                data, relativePath: "pos\(position)/\(name).f16")
        } else {
            try data.write(to: directory.appendingPathComponent("\(name).f16"), options: .atomic)
        }
    }
}

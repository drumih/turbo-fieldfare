import Foundation
import Metal
import TinyTitanCore

extension RealForwardRunner {
    static let rawGateUpCaptureRequested =
        ProcessInfo.processInfo.environment["TINYTITAN_ACT_DUMP_MOE_GATE_UP"] == "1"

    func rawGateUpCaptureBuffers(
        layer: Int, position: Int
    ) throws -> (gate: MTLBuffer, up: MTLBuffer)? {
        guard Self.rawGateUpCaptureRequested,
            activationDumpActive(position: position), layer <= dumpLayerLimit
        else { return nil }
        guard activationCapture != nil, let moeRawGateUpCapture else {
            throw GoldenCaptureError.missingCaptureData("raw gate/up capture buffers")
        }
        return moeRawGateUpCapture
    }

    func dumpRawGateUp(layer: Int, position: Int) throws {
        guard Self.rawGateUpCaptureRequested,
            activationDumpActive(position: position), layer <= dumpLayerLimit
        else { return }
        guard let activationCapture, let buffers = moeRawGateUpCapture else {
            throw GoldenCaptureError.missingCaptureData("raw gate/up capture store or buffers")
        }
        let count = cfg.topKExperts * cfg.moeIntermediateSize
        guard buffers.gate.length >= count * MemoryLayout<Float>.stride,
            buffers.up.length >= count * MemoryLayout<Float>.stride
        else {
            throw GoldenCaptureError.missingCaptureData("raw gate/up capture buffer bounds")
        }
        let gate = buffers.gate.contents().bindMemory(to: Float.self, capacity: count)
        let up = buffers.up.contents().bindMemory(to: Float.self, capacity: count)
        try activationCapture.captureRawGateUp(
            layer: layer, position: position, slotCount: cfg.topKExperts,
            gate: Array(UnsafeBufferPointer(start: gate, count: count)),
            up: Array(UnsafeBufferPointer(start: up, count: count)))
    }
}

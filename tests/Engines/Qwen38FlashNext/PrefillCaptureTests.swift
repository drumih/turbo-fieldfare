import Foundation
import Metal
import Testing

@testable import Qwen38FlashNext

@Suite struct PrefillCaptureTests {
    @Test func chunk32RowsUseAbsolutePositionsAndOriginalRowOffsets() throws {
        let positions = try ActivationDumpPositionSet([33, 35, 63])
        let rows = RealForwardRunner.prefillCaptureRows(
            startPosition: 32, tokenCount: 32, positions: positions)

        #expect(
            rows == [
                PrefillCaptureRow(row: 1, position: 33),
                PrefillCaptureRow(row: 3, position: 35),
                PrefillCaptureRow(row: 31, position: 63),
            ])
    }

    @Test func detailRowsIncludeTheLimitButEntryRowsDoNotUseIt() throws {
        let positions = try ActivationDumpPositionSet([33])
        let included = RealForwardRunner.prefillDetailCaptureRows(
            layer: 3, layerLimit: 3, startPosition: 32, tokenCount: 32,
            positions: positions)
        let excluded = RealForwardRunner.prefillDetailCaptureRows(
            layer: 4, layerLimit: 3, startPosition: 32, tokenCount: 32,
            positions: positions)
        let entry = RealForwardRunner.prefillCaptureRows(
            startPosition: 32, tokenCount: 32, positions: positions)

        #expect(included == [PrefillCaptureRow(row: 1, position: 33)])
        #expect(excluded.isEmpty)
        #expect(entry == included)
    }

    @Test func snapshotCapturesOnlyTheSelectedRowAtItsActualPosition() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let values: [Float16] = [91, 92, 101, 102, 103, 96]
        let source = try #require(
            device.makeBuffer(
                length: values.count * MemoryLayout<Float16>.stride,
                options: .storageModeShared))
        values.withUnsafeBufferPointer { input in
            guard let baseAddress = input.baseAddress else { return }
            source.contents().copyMemory(
                from: baseAddress, byteCount: input.count * MemoryLayout<Float16>.stride)
        }
        let commandBuffer = try #require(queue.makeCommandBuffer())
        let snapshot = try ActivationDumpSnapshot.encode(
            name: "L2_attn_in", buffer: source, count: 3, position: 33,
            offset: 2 * MemoryLayout<Float16>.stride,
            commandBuffer: commandBuffer, device: device)
        let replacement = try #require(
            device.makeBuffer(
                length: 3 * MemoryLayout<Float16>.stride, options: .storageModeShared))
        replacement.contents().bindMemory(to: Float16.self, capacity: 3).update(
            repeating: 77, count: 3)
        let overwrite = try #require(commandBuffer.makeBlitCommandEncoder())
        overwrite.copy(
            from: replacement, sourceOffset: 0,
            to: source, destinationOffset: 2 * MemoryLayout<Float16>.stride,
            size: 3 * MemoryLayout<Float16>.stride)
        overwrite.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        #expect(commandBuffer.error == nil)

        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent(".build/prefill-capture-tests/\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try GoldenCaptureStore(
            root: root, positions: ActivationDumpPositionSet([33]), maxBytes: 1_024)
        let data = Data(
            bytes: snapshot.buffer.contents(),
            count: snapshot.count * MemoryLayout<Float16>.stride)
        try store.write(data, relativePath: "pos\(snapshot.position)/\(snapshot.name).f16")

        let captured = try Data(
            contentsOf: root.appendingPathComponent("pos33/L2_attn_in.f16"))
        let expected: [Float16] = [101, 102, 103]
        #expect(captured == expected.withUnsafeBufferPointer { Data(buffer: $0) })
        let overwritten = source.contents().bindMemory(to: Float16.self, capacity: values.count)
        #expect(
            Array(UnsafeBufferPointer(start: overwritten.advanced(by: 2), count: 3))
                == [77, 77, 77])
        #expect(
            !FileManager.default.fileExists(
                atPath: root.appendingPathComponent("pos32/L2_attn_in.f16").path))
    }
}

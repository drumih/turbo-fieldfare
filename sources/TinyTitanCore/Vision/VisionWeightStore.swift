import Foundation
import Darwin

/// The BF16/F16/F32 tensors of a vision safetensors sidecar, read through a
/// read-only mapping. The sidecar is a bounded model asset (0.6–0.9 GB), not an
/// arbitrary document; `fstat` bounds the mapping before it is created.
///
/// unchecked-invariant: the mapping is immutable for the store's lifetime, and
/// the only mutable state is `metadata`, populated once during init. Callers
/// read tensors concurrently without mutating the file.
package final class VisionWeightStore: @unchecked Sendable {
    private let descriptor: Int32
    private let base: UnsafeMutableRawPointer
    private let length: Int
    private let dataOffset: Int
    private let metadata: [String: TensorInfo]

    private struct TensorInfo: Sendable {
        let dtype: String
        let shape: [Int]
        let start: Int
        let end: Int
    }

    package init(path: URL) throws {
        let fd = open(path.path, O_RDONLY)
        guard fd >= 0 else {
            throw VisionTowerError.io("cannot open \(path.path)")
        }
        var status = stat()
        guard fstat(fd, &status) == 0, status.st_size > 8 else {
            close(fd)
            throw VisionTowerError.io("cannot stat \(path.path)")
        }
        let size = Int(status.st_size)
        guard
            let mapped = mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0),
            mapped != MAP_FAILED
        else {
            close(fd)
            throw VisionTowerError.io("cannot map \(path.path)")
        }
        let bytes = mapped.assumingMemoryBound(to: UInt8.self)
        var headerLength: UInt64 = 0
        withUnsafeMutableBytes(of: &headerLength) { target in
            target.copyMemory(from: UnsafeRawBufferPointer(start: bytes, count: 8))
        }
        let headerBytes = Int(headerLength)
        guard headerBytes > 0, 8 + headerBytes <= size else {
            munmap(mapped, size)
            close(fd)
            throw VisionTowerError.io("invalid safetensors header in \(path.path)")
        }
        let headerData = Data(bytes: bytes + 8, count: headerBytes)
        guard
            let object = try JSONSerialization.jsonObject(with: headerData) as? [String: Any]
        else {
            munmap(mapped, size)
            close(fd)
            throw VisionTowerError.io("safetensors header is not JSON")
        }
        var info: [String: TensorInfo] = [:]
        info.reserveCapacity(object.count)
        for (name, value) in object where name != "__metadata__" {
            guard let dict = value as? [String: Any],
                let dtype = dict["dtype"] as? String,
                let shape = dict["shape"] as? [Int],
                let offsets = dict["data_offsets"] as? [Int], offsets.count == 2
            else {
                munmap(mapped, size)
                close(fd)
                throw VisionTowerError.io("invalid tensor metadata for \(name)")
            }
            let start = 8 + headerBytes + offsets[0]
            let end = 8 + headerBytes + offsets[1]
            guard start >= 8 + headerBytes, end <= size, start <= end else {
                munmap(mapped, size)
                close(fd)
                throw VisionTowerError.io("tensor \(name) lies outside the file")
            }
            info[name] = TensorInfo(dtype: dtype, shape: shape, start: start, end: end)
        }
        self.descriptor = fd
        self.base = mapped
        self.length = size
        self.dataOffset = 8 + headerBytes
        self.metadata = info
    }

    deinit {
        munmap(base, length)
        close(descriptor)
    }

    package var tensorNames: [String] { metadata.keys.sorted() }

    package func shape(of name: String) -> [Int]? {
        metadata[name]?.shape
    }

    /// One tensor as row-major Float32. A name may be given with or without the
    /// checkpoint's `model.visual.` prefix.
    package func float(named name: String) throws -> [Float] {
        guard let info = metadata[name] ?? metadata["model.visual." + name] else {
            throw VisionTowerError.missingTensor(name)
        }
        let elements = info.shape.reduce(1, *)
        let bytes = info.end - info.start
        let source = base.advanced(by: info.start).assumingMemoryBound(to: UInt8.self)
        switch info.dtype {
        case "BF16":
            guard bytes == elements * 2 else {
                throw VisionTowerError.io("BF16 size mismatch for \(name)")
            }
            var result = [Float](repeating: 0, count: elements)
            let words = UnsafeRawPointer(source).assumingMemoryBound(to: UInt16.self)
            for index in 0..<elements {
                result[index] = Float(bitPattern: UInt32(words[index]) << 16)
            }
            return result
        case "F16":
            guard bytes == elements * 2 else {
                throw VisionTowerError.io("F16 size mismatch for \(name)")
            }
            var result = [Float](repeating: 0, count: elements)
            let words = UnsafeRawPointer(source).assumingMemoryBound(to: UInt16.self)
            for index in 0..<elements {
                result[index] = Float(Float16(bitPattern: words[index]))
            }
            return result
        case "F32":
            guard bytes == elements * 4 else {
                throw VisionTowerError.io("F32 size mismatch for \(name)")
            }
            var result = [Float](repeating: 0, count: elements)
            result.withUnsafeMutableBytes { target in
                target.copyMemory(from: UnsafeRawBufferPointer(start: source, count: bytes))
            }
            return result
        default:
            throw VisionTowerError.io("unsupported tensor dtype \(info.dtype) for \(name)")
        }
    }
}

package enum VisionTowerError: Error, CustomStringConvertible {
    case io(String)
    case missingTensor(String)
    case badGeometry(String)

    package var description: String {
        switch self {
        case .io(let message): message
        case .missingTensor(let name): "vision sidecar has no tensor \(name)"
        case .badGeometry(let message): "vision geometry: \(message)"
        }
    }
}

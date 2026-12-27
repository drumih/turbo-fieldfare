import Darwin
import Foundation
import zlib

public enum KVPrefixSnapshotError: Error, Equatable, CustomStringConvertible {
    case systemCall(name: String, errno: Int32)
    case shortTransfer(name: String, layer: Int, plane: KVPrefixPlane, expected: Int, actual: Int)
    case checksumMismatch(layer: Int, plane: KVPrefixPlane)
    case geometryMismatch
    case invalidPosition(Int)
    case deadlineExceeded(written: Int, expected: Int)
    case closed

    /// Bounded codes for logs. No case carries KV bytes or token IDs.
    public var code: String {
        switch self {
        case .systemCall(let name, _): "\(name)-failed"
        case .shortTransfer(let name, _, _, _, _): "short-\(name)"
        case .checksumMismatch: "checksum-mismatch"
        case .geometryMismatch: "geometry-mismatch"
        case .invalidPosition: "invalid-position"
        case .deadlineExceeded: "deadline"
        case .closed: "closed"
        }
    }

    /// The bytes came back wrong, as opposed to not coming back.
    public var isIntegrityFailure: Bool {
        switch self {
        case .checksumMismatch, .geometryMismatch: true
        default: false
        }
    }

    public var description: String {
        switch self {
        case .systemCall(let name, let code):
            "\(name) failed: errno \(code) (\(String(cString: strerror(code))))"
        case .shortTransfer(let name, let layer, let plane, let expected, let actual):
            "\(name) moved \(actual) of \(expected) bytes at layer \(layer) plane \(plane.rawValue)"
        case .checksumMismatch(let layer, let plane):
            "checksum mismatch at layer \(layer) plane \(plane.rawValue)"
        case .geometryMismatch: "snapshot was taken from a KV cache of another shape"
        case .invalidPosition(let position): "position \(position) cannot be saved"
        case .deadlineExceeded(let written, let expected):
            "deadline passed after \(written) of \(expected) bytes"
        case .closed: "snapshot file is closed"
        }
    }
}

/// What a saved prefix needs to come back: where every byte is and what it was.
public struct KVPrefixSnapshotReceipt: Sendable, Equatable {
    public let layout: KVPrefixLayout
    let checksums: [UInt32]
}

/// `pwrite` and `pread`, replaceable so tests can fail them.
struct KVPrefixSnapshotIO: Sendable {
    var write: @Sendable (Int32, UnsafeRawPointer, Int, off_t) -> Int = { Darwin.pwrite($0, $1, $2, $3) }
    var read: @Sendable (Int32, UnsafeMutableRawPointer, Int, off_t) -> Int = { Darwin.pread($0, $1, $2, $3) }
}

public struct KVPrefixSnapshotVolume: Sendable, Equatable {
    public let fileSystem: String
    public let isLocal: Bool
    public let availableBytes: Int

    public init(fileSystem: String, isLocal: Bool, availableBytes: Int) {
        self.fileSystem = fileSystem
        self.isLocal = isLocal
        self.availableBytes = availableBytes
    }

    /// Reclaim of an unnamed file after a crash was checked on APFS only.
    public var isSupported: Bool { isLocal && fileSystem == "apfs" }
}

/// Scratch storage for one saved prefix that cannot outlive its owner.
///
/// The name is removed before the first byte is written, so the kernel frees the
/// space when the descriptor closes, however the process ends. A crash between
/// the two calls leaves one empty file, which `sweepAbandoned` removes.
public final class KVPrefixSnapshotFile {
    static let namePrefix = "turbofieldfare-kv-"
    static let pieceBytes = 4 << 20

    private var descriptor: Int32
    private let io: KVPrefixSnapshotIO

    private init(descriptor: Int32, io: KVPrefixSnapshotIO) {
        self.descriptor = descriptor
        self.io = io
    }

    deinit { close() }

    public static func create(in directory: URL) throws -> KVPrefixSnapshotFile {
        try create(in: directory, io: KVPrefixSnapshotIO())
    }

    static func create(in directory: URL, io: KVPrefixSnapshotIO) throws -> KVPrefixSnapshotFile {
        let path = directory
            .appendingPathComponent("\(namePrefix)\(getpid())-\(UUID().uuidString)").path
        // O_CLOEXEC: a child that inherited the descriptor would keep the space.
        let descriptor = open(path, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard descriptor >= 0 else {
            throw KVPrefixSnapshotError.systemCall(name: "open", errno: errno)
        }
        let file = KVPrefixSnapshotFile(descriptor: descriptor, io: io)
        guard unlink(path) == 0 else {
            throw KVPrefixSnapshotError.systemCall(name: "unlink", errno: errno)
        }
        // Expert streaming depends on the page cache; hundreds of megabytes of
        // KV must not push weights out of it.
        guard fcntl(descriptor, F_NOCACHE, 1) == 0 else {
            throw KVPrefixSnapshotError.systemCall(name: "fcntl", errno: errno)
        }
        return file
    }

    public func close() {
        guard descriptor >= 0 else { return }
        _ = Darwin.close(descriptor)
        descriptor = -1
    }

    func status() throws -> stat {
        guard descriptor >= 0 else { throw KVPrefixSnapshotError.closed }
        var value = stat()
        guard fstat(descriptor, &value) == 0 else {
            throw KVPrefixSnapshotError.systemCall(name: "fstat", errno: errno)
        }
        return value
    }

    /// The raw descriptor, for tests that check its flags and cached pages.
    var descriptorForTesting: Int32 { descriptor }

    func write(_ bytes: UnsafeRawBufferPointer,
               region: KVPrefixRegion,
               beforePiece: () throws -> Void) throws {
        try transfer(name: "write", region: region, beforePiece: beforePiece) { offset, count in
            io.write(descriptor, bytes.baseAddress! + offset, count, off_t(region.fileOffset + offset))
        }
    }

    func read(into bytes: UnsafeMutableRawBufferPointer,
              region: KVPrefixRegion,
              beforePiece: () throws -> Void) throws {
        try transfer(name: "read", region: region, beforePiece: beforePiece) { offset, count in
            io.read(descriptor, bytes.baseAddress! + offset, count, off_t(region.fileOffset + offset))
        }
    }

    private func transfer(name: String,
                          region: KVPrefixRegion,
                          beforePiece: () throws -> Void,
                          move: (Int, Int) -> Int) throws {
        guard descriptor >= 0 else { throw KVPrefixSnapshotError.closed }
        var done = 0
        while done < region.byteCount {
            try beforePiece()
            let moved = move(done, min(Self.pieceBytes, region.byteCount - done))
            if moved < 0 {
                if errno == EINTR { continue }
                throw KVPrefixSnapshotError.systemCall(name: name, errno: errno)
            }
            guard moved > 0 else {
                throw KVPrefixSnapshotError.shortTransfer(name: name,
                                                          layer: region.layer,
                                                          plane: region.plane,
                                                          expected: region.byteCount,
                                                          actual: done)
            }
            done += moved
        }
    }

    static func checksum(_ bytes: UnsafeRawBufferPointer) -> UInt32 {
        var value = crc32(0, nil, 0)
        var offset = 0
        while offset < bytes.count {
            let count = min(pieceBytes, bytes.count - offset)
            value = crc32(value,
                          (bytes.baseAddress! + offset).assumingMemoryBound(to: Bytef.self),
                          uInt(count))
            offset += count
        }
        return UInt32(truncatingIfNeeded: value)
    }

    public static func volume(of directory: URL) throws -> KVPrefixSnapshotVolume {
        var value = statfs()
        guard statfs(directory.path, &value) == 0 else {
            throw KVPrefixSnapshotError.systemCall(name: "statfs", errno: errno)
        }
        let name = withUnsafeBytes(of: value.f_fstypename) { raw in
            String(decoding: raw.prefix { $0 != 0 }, as: UTF8.self)
        }
        return KVPrefixSnapshotVolume(
            fileSystem: name,
            isLocal: value.f_flags & UInt32(MNT_LOCAL) != 0,
            availableBytes: Int(clamping: value.f_bavail) * Int(value.f_bsize))
    }

    /// Removes names left by a process that died between `open` and `unlink`.
    ///
    /// Only an empty regular file whose recorded owner is gone qualifies: a
    /// named snapshot never holds data, so anything with content is not ours.
    @discardableResult
    public static func sweepAbandoned(in directory: URL) throws -> Int {
        let names = try FileManager.default.contentsOfDirectory(atPath: directory.path)
        var removed = 0
        for name in names where name.hasPrefix(namePrefix) {
            let rest = name.dropFirst(namePrefix.count)
            guard let dash = rest.firstIndex(of: "-"),
                  let owner = pid_t(rest[..<dash]), owner > 0,
                  UUID(uuidString: String(rest[rest.index(after: dash)...])) != nil,
                  kill(owner, 0) == -1, errno == ESRCH else { continue }
            let path = directory.appendingPathComponent(name).path
            var value = stat()
            guard lstat(path, &value) == 0,
                  value.st_mode & S_IFMT == S_IFREG,
                  value.st_uid == getuid(),
                  value.st_size == 0 else { continue }
            guard unlink(path) == 0 || errno == ENOENT else {
                throw KVPrefixSnapshotError.systemCall(name: "unlink", errno: errno)
            }
            removed += 1
        }
        return removed
    }
}

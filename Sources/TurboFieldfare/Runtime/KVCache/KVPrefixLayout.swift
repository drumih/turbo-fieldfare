import Foundation

/// The storage shape a saved prefix depends on. Two caches with equal geometry
/// put the same position in the same bytes.
public struct KVPrefixGeometry: Sendable, Equatable {
    let slidingWindowTokens: Int
    let capacityTokens: [Int]
    let strides: [Int]
    let isSliding: [Bool]
}

public enum KVPrefixPlane: String, Sendable, Equatable, CaseIterable {
    case key = "K"
    case value = "V"
}

/// One contiguous run of rows in one KV buffer, and where it sits in the file.
struct KVPrefixRegion: Sendable, Equatable {
    let layer: Int
    let plane: KVPrefixPlane
    let bufferOffset: Int
    let byteCount: Int
    let fileOffset: Int
}

/// Which bytes a prefix of `position` tokens needs.
///
/// A sliding layer contributes only its window: attention never reads further
/// back, and the ring has already overwritten most of it. That is also why the
/// result can be restored at `position` and nowhere below it.
public struct KVPrefixLayout: Sendable, Equatable {
    public let position: Int
    public let byteCount: Int
    static let pageBytes = 16_384
    let geometry: KVPrefixGeometry
    let regions: [KVPrefixRegion]

    init(position: Int, geometry: KVPrefixGeometry) throws {
        guard position > 0, let limit = geometry.capacityTokens.max(), position <= limit else {
            throw KVPrefixSnapshotError.invalidPosition(position)
        }
        var regions: [KVPrefixRegion] = []
        var fileOffset = 0
        for layer in geometry.strides.indices {
            let stride = geometry.strides[layer]
            let rows = Self.physicalRows(position: position, layer: layer, geometry: geometry)
            for plane in KVPrefixPlane.allCases {
                for run in rows {
                    regions.append(KVPrefixRegion(layer: layer,
                                                  plane: plane,
                                                  bufferOffset: run.lowerBound * stride,
                                                  byteCount: run.count * stride,
                                                  fileOffset: fileOffset))
                    fileOffset += run.count * stride
                }
            }
        }
        self.position = position
        self.byteCount = fileOffset
        self.geometry = geometry
        self.regions = regions
    }

    private static func physicalRows(position: Int,
                                     layer: Int,
                                     geometry: KVPrefixGeometry) -> [Range<Int>] {
        let capacity = geometry.capacityTokens[layer]
        // Whole pages, so uncached I/O stays direct. The extra rows are ones
        // attention never reads at this position.
        let pageRows = max(1, Self.pageBytes / geometry.strides[layer])
        func pages(_ rows: Range<Int>) -> Range<Int> {
            rows.lowerBound / pageRows * pageRows
                ..< min(capacity, (rows.upperBound + pageRows - 1) / pageRows * pageRows)
        }
        guard geometry.isSliding[layer] else { return [pages(0..<position)] }
        let count = min(position, geometry.slidingWindowTokens, capacity)
        let first = (position - count) % capacity
        let head = min(count, capacity - first)
        return head == count
            ? [pages(first..<(first + count))]
            : [pages(first..<capacity), pages(0..<(count - head))]
    }
}

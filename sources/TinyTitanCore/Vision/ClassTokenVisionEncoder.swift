import Foundation

/// Image bytes → text-width rows for the class-token vision transformer. The
/// geometry and sidecar location come from the plugin; the load/cache/forward
/// sequence is shared by every install of that architecture.
package enum ClassTokenVisionEncoder {
    package static func isAvailable(sidecar: URL) -> Bool {
        FileManager.default.fileExists(atPath: sidecar.path)
    }

    package static func encode(
        image data: Data, sidecar: URL, config: ClassTokenVisionConfig
    ) throws -> EncodedMedia {
        let decoded = try VisionImage.decode(data)
        let processed = try ClassTokenVisionPreprocessor.pixelValues(
            rgb: decoded.bytes, width: decoded.width, height: decoded.height,
            config: config)
        let tower = try Cache.shared.tower(for: sidecar, config: config)
        let rows = try tower.forward(
            pixelValues: processed.pixelValues,
            gridHeight: processed.gridHeight,
            gridWidth: processed.gridWidth)
        return EncodedMedia(
            tokenCount: processed.tokenCount,
            hiddenSize: config.textHidden, rows: rows)
    }

    /// unchecked-invariant: `ClassTokenVisionTower` holds only immutable weights
    /// after `init` and every `forward` allocates its own scratch, so concurrent
    /// reads are safe; the lock guards the dictionary, not the tower.
    private final class Cache: @unchecked Sendable {
        static let shared = Cache()
        private let lock = NSLock()
        private var towers: [String: ClassTokenVisionTower] = [:]

        func tower(
            for url: URL, config: ClassTokenVisionConfig
        ) throws -> ClassTokenVisionTower {
            let key = url.standardizedFileURL.path + "#" + config.cacheKey
            lock.lock()
            if let existing = towers[key] {
                lock.unlock()
                return existing
            }
            lock.unlock()
            let store = try VisionWeightStore(path: url)
            let tower = try ClassTokenVisionTower(config: config, store: store)
            lock.lock()
            towers[key] = tower
            lock.unlock()
            return tower
        }
    }
}

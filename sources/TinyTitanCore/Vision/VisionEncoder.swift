import Foundation

/// Turns image bytes into the text-width rows a runner injects at an image's
/// placeholder positions. The tower geometry and the sidecar location are
/// supplied by the plugin; this type owns only the load/cache/forward sequence,
/// so every family that ships the same ViT shares one implementation.
package enum VisionEncoder {
    package static func isAvailable(sidecar: URL) -> Bool {
        FileManager.default.fileExists(atPath: sidecar.path)
    }

    package static func encode(
        image data: Data, sidecar: URL, config: VisionTowerConfig
    ) throws -> EncodedMedia {
        let tower = try TowerCache.shared.tower(
            for: sidecar, config: config)
        let processed = try VisionImage.patches(data: data, config: config)
        let tokens = processed.patches.count / config.patchElements
        let sampler = try VisionPositions.sampler(
            plane: VisionPositions.Plane(
                height: processed.grid.gridHeight,
                width: processed.grid.gridWidth, temporal: 1),
            side: config.positionGridSide, merge: config.spatialMergeSize,
            alignCorners: config.positionAlignCorners)
        let rows = try tower.forward(
            patches: processed.patches, tokens: tokens,
            positionIndices: sampler.indices,
            positionWeights: sampler.weights,
            positionIDs: sampler.positionIDs)
        return EncodedMedia(
            tokenCount: processed.grid.mergedTokenCount,
            hiddenSize: config.outHiddenSize, rows: rows)
    }

    /// One loaded tower per (sidecar, geometry).
    ///
    /// unchecked-invariant: `VisionTower` holds only immutable weights after
    /// `init` and every `forward` allocates its own scratch, so concurrent
    /// reads are safe; the lock guards the cache dictionary, not the tower.
    private final class TowerCache: @unchecked Sendable {
        static let shared = TowerCache()
        private let lock = NSLock()
        private var towers: [String: VisionTower] = [:]

        func tower(for url: URL, config: VisionTowerConfig) throws -> VisionTower {
            let key = url.standardizedFileURL.path + "#" + config.cacheKey
            lock.lock()
            if let existing = towers[key] {
                lock.unlock()
                return existing
            }
            lock.unlock()
            let store = try VisionWeightStore(path: url)
            let tower = try VisionTower(config: config, store: store)
            lock.lock()
            towers[key] = tower
            lock.unlock()
            return tower
        }
    }
}

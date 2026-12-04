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

    /// Video: sample-independent row assembly. The caller supplies the frames
    /// and their timestamps; this packs them, runs the tower with per-frame
    /// attention and returns one row block per temporal group.
    public static func encodeVideo(
        frames: [VisionImage.RGB], timestamps: [Double],
        sidecar: URL, config: VisionTowerConfig
    ) throws -> EncodedVideo {
        guard frames.count == timestamps.count, !frames.isEmpty else {
            throw VisionTowerError.badGeometry(
                "a video needs one timestamp per frame")
        }
        let processed = try VideoPreprocessor.patches(frames: frames, config: config)
        let sampler = try VisionPositions.sampler(
            plane: VisionPositions.Plane(
                height: processed.gridH, width: processed.gridW,
                temporal: processed.gridT),
            side: config.positionGridSide, merge: config.spatialMergeSize,
            alignCorners: config.positionAlignCorners)
        let tower = try TowerCache.shared.tower(for: sidecar, config: config)
        let rows = try tower.forward(
            patches: processed.patches,
            tokens: processed.patches.count / config.patchElements,
            positionIndices: sampler.indices, positionWeights: sampler.weights,
            positionIDs: sampler.positionIDs,
            segmentLengths: Array(
                repeating: processed.gridH * processed.gridW,
                count: processed.gridT))
        let frameTokenCount = processed.gridH * processed.gridW / config.mergeUnit
        var groupTimestamps: [Double] = []
        groupTimestamps.reserveCapacity(processed.gridT)
        for group in 0..<processed.gridT {
            let first = min(group * config.temporalPatchSize, timestamps.count - 1)
            let second = min(first + config.temporalPatchSize - 1, timestamps.count - 1)
            groupTimestamps.append((timestamps[first] + timestamps[second]) / 2)
        }
        return EncodedVideo(
            frameTokenCount: frameTokenCount, groupCount: processed.gridT,
            hiddenSize: config.outHiddenSize, rows: rows,
            timestamps: groupTimestamps)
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

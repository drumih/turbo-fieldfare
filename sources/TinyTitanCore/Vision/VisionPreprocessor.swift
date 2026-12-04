import Foundation

/// Turns a decoded RGB image into the flattened patch rows the vision tower
/// consumes, in the Qwen2/3/4 image processor's order:
///
/// `[merge_row, merge_col, merge_i, merge_j, channel, temporal, patch_h, patch_w]`
///
/// An image has one temporal frame, duplicated across the processor's
/// `temporal_patch_size` slots. The caller must resize to a multiple of
/// `patchSize * spatialMergeSize`; `patchGrid` reports the resulting token grid.
package enum VisionPreprocessor {
    package struct PatchGrid: Sendable, Equatable {
        package let gridHeight: Int
        package let gridWidth: Int
        package var patchCount: Int { gridHeight * gridWidth }
        package var mergedTokenCount: Int {
            (gridHeight / 2) * (gridWidth / 2)
        }
    }

    package static func patchGrid(
        width: Int, height: Int, config: VisionTowerConfig
    ) throws -> PatchGrid {
        let factor = config.patchSize * config.spatialMergeSize
        guard width > 0, height > 0, width % factor == 0, height % factor == 0 else {
            throw VisionTowerError.badGeometry(
                "image \(width)×\(height) is not a multiple of \(factor)")
        }
        return PatchGrid(
            gridHeight: height / config.patchSize,
            gridWidth: width / config.patchSize)
    }

    /// `rgb` is row-major, three bytes per pixel, top-left origin.
    package static func patches(
        rgb: [UInt8], width: Int, height: Int, config: VisionTowerConfig
    ) throws -> (patches: [Float], grid: PatchGrid) {
        let grid = try patchGrid(width: width, height: height, config: config)
        guard rgb.count == width * height * 3 else {
            throw VisionTowerError.badGeometry("rgb buffer is not width×height×3")
        }
        let patch = config.patchSize
        let merge = config.spatialMergeSize
        let channels = config.inChannels
        let temporal = config.temporalPatchSize
        var values: [Float] = []
        values.reserveCapacity(grid.patchCount * config.patchElements)
        let mergesHigh = grid.gridHeight / merge
        let mergesWide = grid.gridWidth / merge
        for mergeRow in 0..<mergesHigh {
            for mergeColumn in 0..<mergesWide {
                for innerRow in 0..<merge {
                    for innerColumn in 0..<merge {
                        let rowBase = (mergeRow * merge + innerRow) * patch
                        let columnBase = (mergeColumn * merge + innerColumn) * patch
                        for channel in 0..<channels {
                            for _ in 0..<temporal {
                                for patchRow in 0..<patch {
                                    for patchColumn in 0..<patch {
                                        let pixel =
                                            (rowBase + patchRow) * width
                                            + columnBase + patchColumn
                                        let byte = rgb[pixel * 3 + channel]
                                        values.append(Float(byte) / 127.5 - 1.0)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return (values, grid)
    }
}

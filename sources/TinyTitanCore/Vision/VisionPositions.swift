import Foundation

/// The per-patch tensors the vision tower needs but the image processor does
/// not produce: the bilinear taps into the learned position table, and the
/// block-major (h, w) rotary positions.
///
/// This is a direct port of Transformers 5.26's `vision_utils` sampler, for the
/// one-image case the server serves. Patches are laid out in spatial-merge
/// block order, matching the image processor's flattening.
package enum VisionPositions {
    package struct Plane: Sendable, Equatable {
        package let height: Int
        package let width: Int
        package let temporal: Int
        package var patchCount: Int { temporal * height * width }
        package var tokenCount: Int { patchCount }

        package init(height: Int, width: Int, temporal: Int) {
            self.height = height
            self.width = width
            self.temporal = temporal
        }
    }

    package struct Sampler: Sendable, Equatable {
        package let indices: [Int32]
        package let weights: [Float]
        package let positionIDs: [Int32]
        package let taps: Int

        package var patchCount: Int { positionIDs.count / 2 }
    }

    /// Bilinear taps into the `side × side` learned position table, plus the
    /// block-major rotary positions, for one `(t, h, w)` grid.
    package static func sampler(
        plane: Plane, side: Int, merge: Int,
        alignCorners: Bool = false
    ) throws -> Sampler {
        guard plane.height > 0, plane.width > 0, plane.temporal > 0,
            plane.height % merge == 0, plane.width % merge == 0
        else {
            throw VisionTowerError.badGeometry(
                "grid \(plane.temporal)×\(plane.height)×\(plane.width) is not divisible by merge \(merge)"
            )
        }
        let perFrame = plane.height * plane.width
        let blocksWide = plane.width / merge
        let taps = 2  // bilinear: floor, floor + 1
        var indices = [Int32]()
        var weights = [Float]()
        var positionIDs = [Int32]()
        indices.reserveCapacity(plane.patchCount * taps * taps)
        weights.reserveCapacity(plane.patchCount * taps * taps)
        positionIDs.reserveCapacity(plane.patchCount * 2)
        for _ in 0..<plane.temporal {
            for within in 0..<perFrame {
                let innerColumn = within % merge
                let innerRow = (within / merge) % merge
                let blockColumn = (within / (merge * merge)) % blocksWide
                let blockRow = within / (merge * merge * blocksWide)
                let row = blockRow * merge + innerRow
                let column = blockColumn * merge + innerColumn
                let rowTaps = axisTaps(
                    index: row, size: plane.height, side: side,
                    alignCorners: alignCorners)
                let columnTaps = axisTaps(
                    index: column, size: plane.width, side: side,
                    alignCorners: alignCorners)
                for heightTap in 0..<taps {
                    for widthTap in 0..<taps {
                        indices.append(
                            Int32(
                                rowTaps.indices[heightTap] * side
                                    + columnTaps.indices[widthTap]))
                        weights.append(
                            rowTaps.weights[heightTap] * columnTaps.weights[widthTap])
                    }
                }
                positionIDs.append(Int32(row))
                positionIDs.append(Int32(column))
            }
        }
        return Sampler(
            indices: indices, weights: weights,
            positionIDs: positionIDs, taps: taps)
    }

    private struct AxisTaps {
        let indices: [Int]
        let weights: [Float]
    }

    /// Half-pixel-centre bilinear sampling, with border clamping: the same
    /// arithmetic `F.interpolate(align_corners=False)` performs.
    private static func axisTaps(
        index: Int, size: Int, side: Int, alignCorners: Bool
    ) -> AxisTaps {
        // Float32 arithmetic, not Double: the reference computes `src`, the
        // distance and the weights in float32, and matching its rounding keeps
        // the taps bit-identical at a 1e-6 bound.
        let source: Float
        if alignCorners {
            source = Float(index) * Float(side - 1) / Float(max(size - 1, 1))
        } else {
            source = (Float(index) + 0.5) * Float(side) / Float(size) - 0.5
        }
        let floorValue = Int(source.rounded(.down))
        var indices = [Int](repeating: 0, count: 2)
        var weights = [Float](repeating: 0, count: 2)
        for tap in 0..<2 {
            let raw = floorValue + tap
            indices[tap] = min(max(raw, 0), side - 1)
            let distance = abs(source - Float(floorValue) - Float(tap))
            weights[tap] = max(1 - distance, 0)
        }
        return AxisTaps(indices: indices, weights: weights)
    }
}

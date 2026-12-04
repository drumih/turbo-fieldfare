import Foundation

/// Video preprocessing for the Qwen2-VL-lineage tower: sample-independent
/// geometry (the caller supplies the frames), whole-clip `smart_resize`, the
/// processor's ImageNet normalisation, and temporal patch packing.
///
/// The caller is responsible for frame extraction and for choosing which
/// frames represent the clip; this turns a list of equal-sized RGB frames into
/// the patch rows the tower consumes.
package enum VideoPreprocessor {
    package static let defaultMinPixels = 128 * 32 * 32
    package static let defaultMaxPixels = 32 * 32 * 768

    package struct Output: Sendable, Equatable {
        package let patches: [Float]
        package let gridT: Int
        package let gridH: Int
        package let gridW: Int
    }

    package static func smartResize(
        numFrames: Int, height: Int, width: Int,
        temporalFactor: Int, factor: Int,
        minPixels: Int, maxPixels: Int
    ) throws -> (height: Int, width: Int) {
        guard numFrames >= temporalFactor else {
            throw VisionTowerError.badGeometry(
                "a video needs at least \(temporalFactor) frames, got \(numFrames)")
        }
        var height = height
        var width = width
        if height < factor || width < factor {
            let scale = max(Double(factor) / Double(height), Double(factor) / Double(width))
            height = Int(Double(height) * scale)
            width = Int(Double(width) * scale)
        }
        guard Double(max(height, width)) / Double(min(height, width)) <= 200 else {
            throw VisionTowerError.badGeometry("video aspect ratio exceeds 200")
        }
        func roundToFactor(_ value: Int) -> Int {
            Int((Double(value) / Double(factor)).rounded(.toNearestOrEven)) * factor
        }
        var hBar = roundToFactor(height)
        var wBar = roundToFactor(width)
        let tBar = ((numFrames + temporalFactor - 1) / temporalFactor) * temporalFactor
        let area = tBar * hBar * wBar
        if area > maxPixels {
            let beta = (Double(tBar * height * width) / Double(maxPixels)).squareRoot()
            hBar = max(
                factor, Int((Double(height) / beta / Double(factor)).rounded(.down)) * factor)
            wBar = max(factor, Int((Double(width) / beta / Double(factor)).rounded(.down)) * factor)
        } else if area < minPixels {
            let beta = (Double(minPixels) / Double(tBar * height * width)).squareRoot()
            hBar = Int((Double(height) * beta / Double(factor)).rounded(.up)) * factor
            wBar = Int((Double(width) * beta / Double(factor)).rounded(.up)) * factor
        }
        return (max(hBar, factor), max(wBar, factor))
    }

    package static func patches(
        frames: [VisionImage.RGB], config: VisionTowerConfig,
        minPixels: Int = defaultMinPixels, maxPixels: Int = defaultMaxPixels
    ) throws -> Output {
        guard let first = frames.first, frames.count >= config.temporalPatchSize else {
            throw VisionTowerError.badGeometry(
                "a video needs at least \(config.temporalPatchSize) frames")
        }
        guard frames.allSatisfy({ $0.width == first.width && $0.height == first.height })
        else {
            throw VisionTowerError.badGeometry("video frames must all be the same size")
        }
        var padded = frames
        while padded.count % config.temporalPatchSize != 0 {
            padded.append(first)
        }
        let size = try smartResize(
            numFrames: padded.count, height: first.height, width: first.width,
            temporalFactor: config.temporalPatchSize,
            factor: config.patchSize * config.spatialMergeSize,
            minPixels: minPixels, maxPixels: maxPixels)
        // The video processor's resolved statistics are ±0.5, the same as
        // the image processor's; its class defaults name ImageNet but the
        // initialised processor normalises with 0.5.
        let mean: [Float] = [0.5, 0.5, 0.5]
        let deviation: [Float] = [0.5, 0.5, 0.5]
        var normalized: [[Float]] = []
        normalized.reserveCapacity(padded.count)
        for frame in padded {
            let resized = VisionImage.resizeBicubic(
                frame, height: size.height, width: size.width)
            var values = [Float](repeating: 0, count: resized.bytes.count)
            for pixel in 0..<(size.width * size.height) {
                for channel in 0..<3 {
                    let value = Float(resized.bytes[pixel * 3 + channel]) / 255
                    values[pixel * 3 + channel] = (value - mean[channel]) / deviation[channel]
                }
            }
            normalized.append(values)
        }
        let gridT = padded.count / config.temporalPatchSize
        let gridH = size.height / config.patchSize
        let gridW = size.width / config.patchSize
        let patch = config.patchSize
        let merge = config.spatialMergeSize
        let temporal = config.temporalPatchSize
        var patches: [Float] = []
        patches.reserveCapacity(
            gridT * gridH * gridW * config.patchElements)
        for group in 0..<gridT {
            for blockRow in 0..<(gridH / merge) {
                for blockColumn in 0..<(gridW / merge) {
                    for innerRow in 0..<merge {
                        for innerColumn in 0..<merge {
                            for channel in 0..<3 {
                                for time in 0..<temporal {
                                    let frame = normalized[group * temporal + time]
                                    for row in 0..<patch {
                                        let y =
                                            (blockRow * merge + innerRow) * patch + row
                                        for column in 0..<patch {
                                            let x =
                                                (blockColumn * merge + innerColumn) * patch
                                                + column
                                            patches.append(
                                                frame[(y * size.width + x) * 3 + channel])
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return Output(patches: patches, gridT: gridT, gridH: gridH, gridW: gridW)
    }
}

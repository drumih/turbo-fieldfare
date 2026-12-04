import CoreGraphics
import Foundation
import ImageIO

/// Image decode and the processor's resize, so the vision tower can be fed a
/// real file rather than a pre-flattened patch buffer.
///
/// The resize targets the PIL backend (`Qwen2VLImageProcessorPil`), which is
/// `Image.resize(..., BICUBIC)` followed by the processor's normalisation. The
/// torchvision backend is the config's `image_processor_type` but in
/// Transformers 5.26 it aliases the same class; measured on a 300×200 test
/// image the two agree within one 8-bit step, so PIL's a = -0.5 kernel is the
/// reproducible target and the faster backend adds no information.
package enum VisionImage {
    package struct RGB: Sendable, Equatable {
        package var bytes: [UInt8]
        package var width: Int
        package var height: Int
    }

    /// Decodes PNG/JPEG (anything ImageIO reads) to row-major RGB8, top-left
    /// origin, no EXIF rotation — the same orientation PIL's `Image.open`
    /// presents to the reference processor.
    package static func decode(_ data: Data) throws -> RGB {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
            let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
        else {
            throw VisionTowerError.io("image data is not a decodable image")
        }
        let width = image.width
        let height = image.height
        guard width > 0, height > 0 else {
            throw VisionTowerError.badGeometry("decoded image has no pixels")
        }
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        guard
            let context = CGContext(
                data: &rgba, width: width, height: height,
                bitsPerComponent: 8, bytesPerRow: width * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
                    | CGBitmapInfo.byteOrder32Big.rawValue)
        else {
            throw VisionTowerError.io("cannot allocate the decode bitmap")
        }
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for pixel in 0..<(width * height) {
            rgb[pixel * 3] = rgba[pixel * 4]
            rgb[pixel * 3 + 1] = rgba[pixel * 4 + 1]
            rgb[pixel * 3 + 2] = rgba[pixel * 4 + 2]
        }
        return RGB(bytes: rgb, width: width, height: height)
    }

    /// One frame already decoded by a video reader.
    package static func from(cgImage: CGImage) throws -> RGB {
        let width = cgImage.width
        let height = cgImage.height
        guard width > 0, height > 0 else {
            throw VisionTowerError.badGeometry("decoded frame has no pixels")
        }
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        guard
            let context = CGContext(
                data: &rgba, width: width, height: height,
                bitsPerComponent: 8, bytesPerRow: width * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
                    | CGBitmapInfo.byteOrder32Big.rawValue)
        else {
            throw VisionTowerError.io("cannot allocate the frame bitmap")
        }
        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for pixel in 0..<(width * height) {
            rgb[pixel * 3] = rgba[pixel * 4]
            rgb[pixel * 3 + 1] = rgba[pixel * 4 + 1]
            rgb[pixel * 3 + 2] = rgba[pixel * 4 + 2]
        }
        return RGB(bytes: rgb, width: width, height: height)
    }

    /// The processor's `smart_resize`: round each side to a multiple of
    /// `factor` (banker's rounding, as Python's `round`), then correct the area
    /// into [`minPixels`, `maxPixels`] while keeping the aspect ratio.
    package static func smartResize(
        height: Int, width: Int, factor: Int,
        minPixels: Int, maxPixels: Int
    ) throws -> (height: Int, width: Int) {
        guard height > 0, width > 0 else {
            throw VisionTowerError.badGeometry("image has no pixels")
        }
        guard Double(max(height, width)) / Double(min(height, width)) <= 200 else {
            throw VisionTowerError.badGeometry(
                "aspect ratio \(height):\(width) exceeds the processor's limit of 200")
        }
        func roundToFactor(_ value: Int) -> Int {
            Int((Double(value) / Double(factor)).rounded(.toNearestOrEven)) * factor
        }
        var targetHeight = roundToFactor(height)
        var targetWidth = roundToFactor(width)
        let area = targetHeight * targetWidth
        if area > maxPixels {
            let beta = (Double(height * width) / Double(maxPixels)).squareRoot()
            targetHeight = max(
                factor, Int((Double(height) / beta / Double(factor)).rounded(.down)) * factor)
            targetWidth = max(
                factor, Int((Double(width) / beta / Double(factor)).rounded(.down)) * factor)
        } else if area < minPixels {
            let beta = (Double(minPixels) / Double(height * width)).squareRoot()
            targetHeight =
                Int(
                    (Double(height) * beta / Double(factor)).rounded(.up)) * factor
            targetWidth =
                Int(
                    (Double(width) * beta / Double(factor)).rounded(.up)) * factor
        }
        return (max(targetHeight, factor), max(targetWidth, factor))
    }

    /// PIL's `BICUBIC` (Keys kernel, a = -0.5), separable and rounded to 8 bits
    /// after each pass, which is how `ImagingResample` builds its result.
    package static func resizeBicubic(_ image: RGB, height: Int, width: Int) -> RGB {
        guard image.width > 0, image.height > 0, width > 0, height > 0 else {
            return image
        }
        if width == image.width && height == image.height { return image }
        let horizontal = resamplePass(
            bytes: image.bytes, sourceWidth: image.width, sourceHeight: image.height,
            targetWidth: width, horizontal: true)
        let vertical = resamplePass(
            bytes: horizontal, sourceWidth: width, sourceHeight: image.height,
            targetHeight: height, horizontal: false)
        return RGB(bytes: vertical, width: width, height: height)
    }

    /// One separable pass. `horizontal` resamples columns and keeps the height;
    /// the other resamples rows and keeps the width.
    private static func resamplePass(
        bytes: [UInt8], sourceWidth: Int, sourceHeight: Int,
        targetWidth: Int = 0, targetHeight: Int = 0, horizontal: Bool
    ) -> [UInt8] {
        let sourceSize = horizontal ? sourceWidth : sourceHeight
        let targetSize = horizontal ? targetWidth : targetHeight
        let other = horizontal ? sourceHeight : sourceWidth
        let outputWidth = horizontal ? targetWidth : sourceWidth
        let outputHeight = horizontal ? sourceHeight : targetHeight
        var output = [UInt8](repeating: 0, count: outputWidth * outputHeight * 3)
        let scale = Double(sourceSize) / Double(targetSize)
        let filterScale = max(scale, 1)
        let support = 2.0 * filterScale
        for index in 0..<targetSize {
            let center = (Double(index) + 0.5) * scale
            let start = max(0, Int((center - support + 0.5).rounded(.down)))
            let end = min(sourceSize, Int((center + support - 0.5).rounded(.up)))
            var weights: [(offset: Int, weight: Float)] = []
            weights.reserveCapacity(max(end - start, 1))
            var total: Double = 0
            for position in start..<end {
                let weight = cubic((Double(position) + 0.5 - center) / filterScale)
                if weight != 0 {
                    weights.append((position, Float(weight)))
                    total += weight
                }
            }
            if weights.isEmpty {
                let clamped = min(max(Int(center), 0), sourceSize - 1)
                weights = [(clamped, 1)]
                total = 1
            }
            let inverse = Float(1 / total)
            for otherIndex in 0..<other {
                var sums = (Float(0), Float(0), Float(0))
                for tap in weights {
                    let pixel: Int
                    if horizontal {
                        pixel = otherIndex * sourceWidth + tap.offset
                    } else {
                        pixel = tap.offset * sourceWidth + otherIndex
                    }
                    let weight = tap.weight * inverse
                    sums.0 += weight * Float(bytes[pixel * 3])
                    sums.1 += weight * Float(bytes[pixel * 3 + 1])
                    sums.2 += weight * Float(bytes[pixel * 3 + 2])
                }
                let target: Int
                if horizontal {
                    target = otherIndex * outputWidth + index
                } else {
                    target = index * outputWidth + otherIndex
                }
                output[target * 3] = clampByte(sums.0)
                output[target * 3 + 1] = clampByte(sums.1)
                output[target * 3 + 2] = clampByte(sums.2)
            }
        }
        return output
    }

    /// PIL's bicubic kernel with a = -0.5.
    private static func cubic(_ value: Double) -> Double {
        let a = -0.5
        let x = abs(value)
        if x < 1 {
            return ((a + 2) * x - (a + 3)) * x * x + 1
        }
        if x < 2 {
            return (((x - 5) * x + 8) * x - 4) * a
        }
        return 0
    }

    private static func clampByte(_ value: Float) -> UInt8 {
        UInt8(min(max(value.rounded(), 0), 255))
    }

    /// Decode, smart-resize and patch in one call. `minPixels`/`maxPixels` are
    /// the checkpoint's `shortest_edge`/`longest_edge`.
    package static func patches(
        data: Data, config: VisionTowerConfig,
        minPixels: Int = 65_536, maxPixels: Int = 16_777_216
    ) throws -> (patches: [Float], grid: VisionPreprocessor.PatchGrid) {
        let decoded = try decode(data)
        let factor = config.patchSize * config.spatialMergeSize
        let size = try smartResize(
            height: decoded.height, width: decoded.width, factor: factor,
            minPixels: minPixels, maxPixels: maxPixels)
        let resized = resizeBicubic(decoded, height: size.height, width: size.width)
        return try VisionPreprocessor.patches(
            rgb: resized.bytes, width: resized.width, height: resized.height,
            config: config)
    }
}

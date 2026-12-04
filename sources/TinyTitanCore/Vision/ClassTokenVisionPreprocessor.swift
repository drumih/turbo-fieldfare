import Foundation

/// The class-token tower's preprocessing: pad the image to whole
/// `patchSize × mergeSize` blocks and cut each block into one image token.
///
/// The reference pads on the 0–255 scale with `-1.0` *before* rescale and
/// normalisation, so a padded pixel normalises to `-1.007843…`, not to the
/// image mean.
package enum ClassTokenVisionPreprocessor {
    package struct Output: Sendable, Equatable {
        package let pixelValues: [Float]
        package let gridHeight: Int
        package let gridWidth: Int
        package var tokenCount: Int { gridHeight * gridWidth }
    }

    package static func pixelValues(
        rgb: [UInt8], width: Int, height: Int, config: ClassTokenVisionConfig
    ) throws -> Output {
        let block = config.blockPixels
        guard width > 0, height > 0, rgb.count == width * height * 3 else {
            throw VisionTowerError.badGeometry(
                "RGB buffer is not width×height×3")
        }
        let rows = (height + block - 1) / block
        let columns = (width + block - 1) / block
        let fill = Float((-1.0 / 255.0 - 0.5) / 0.5)
        var values = [Float]()
        values.reserveCapacity(rows * columns * block * block * 3)
        for row in 0..<rows {
            for column in 0..<columns {
                for patchRow in 0..<block {
                    let y = row * block + patchRow
                    for patchColumn in 0..<block {
                        let x = column * block + patchColumn
                        if y < height, x < width {
                            let pixel = (y * width + x) * 3
                            values.append(Float(rgb[pixel]) / 127.5 - 1)
                            values.append(Float(rgb[pixel + 1]) / 127.5 - 1)
                            values.append(Float(rgb[pixel + 2]) / 127.5 - 1)
                        } else {
                            values.append(fill)
                            values.append(fill)
                            values.append(fill)
                        }
                    }
                }
            }
        }
        return Output(pixelValues: values, gridHeight: rows, gridWidth: columns)
    }
}

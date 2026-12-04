import AVFoundation
import Foundation

/// Samples frames from a video file into RGB images and their presentation
/// times. The reference processor defaults to 2 fps, at least 4 and at most
/// 768 frames; this keeps the same bounds and evenly spaced indices.
package enum VideoFrameSampler {
    package struct Sampled: Sendable {
        package let frames: [VisionImage.RGB]
        package let times: [Double]
    }

    package enum Failure: Error, CustomStringConvertible {
        case unreadable(String)
        case noVideoTrack

        package var description: String {
            switch self {
            case .unreadable(let detail): detail
            case .noVideoTrack: "the video has no video track"
            }
        }
    }

    package static func sample(
        video data: Data, fps: Double = 2,
        minFrames: Int = 4, maxFrames: Int = 768
    ) async throws -> Sampled {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("tinytitan-video-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appendingPathComponent("clip.mp4")
        do {
            try data.write(to: file)
        } catch {
            throw Failure.unreadable("cannot stage the video: \(error)")
        }
        let asset = AVURLAsset(url: file)
        let duration: Double
        do {
            duration = try await asset.load(.duration).seconds
        } catch {
            throw Failure.unreadable("cannot read the video duration: \(error)")
        }
        guard duration > 0 else {
            throw Failure.unreadable("the video has no duration")
        }
        let tracks: [AVAssetTrack]
        do {
            tracks = try await asset.loadTracks(withMediaType: .video)
        } catch {
            throw Failure.unreadable("cannot read video tracks: \(error)")
        }
        guard let track = tracks.first else { throw Failure.noVideoTrack }
        let nominal = (try? await track.load(.nominalFrameRate)) ?? 24
        let sourceFPS = nominal > 0 ? Double(nominal) : 24
        let totalFrames = max(1, Int((duration * sourceFPS).rounded()))
        let count = min(
            max(Int((duration * fps).rounded()), minFrames),
            maxFrames, totalFrames)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        let tolerance = CMTime(seconds: 0.5 / sourceFPS, preferredTimescale: 600)
        generator.requestedTimeToleranceBefore = tolerance
        generator.requestedTimeToleranceAfter = tolerance
        var frames: [VisionImage.RGB] = []
        var times: [Double] = []
        frames.reserveCapacity(count)
        times.reserveCapacity(count)
        for index in 0..<count {
            let position =
                count == 1
                ? 0
                : Double(index) * Double(totalFrames - 1) / Double(count - 1)
            let time = CMTime(
                seconds: position / sourceFPS, preferredTimescale: 600)
            do {
                let (image, actual) = try await generator.image(at: time)
                frames.append(try VisionImage.from(cgImage: image))
                times.append(actual.seconds)
            } catch {
                throw Failure.unreadable("cannot decode a video frame: \(error)")
            }
        }
        return Sampled(frames: frames, times: times)
    }
}

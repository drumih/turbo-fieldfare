import Foundation
import TinyTitanCore
import Tokenizers

extension ServerModelSession {
    /// Encode this request's images and videos and rewrite their placeholder
    /// markers into the token runs the runner injects.
    ///
    /// An image is one `<|vision_start|><|image_pad|><|vision_end|>` block,
    /// expanded to the merged token count. A video is one marker in the render;
    /// here it becomes one block per temporal group, each preceded by its
    /// timestamp and carrying `frameTokenCount` pads. Media blocks are collected
    /// in prompt order, so mixed image/video requests keep their positions.
    func expandMedia(
        promptIDs: [Int32], tokenizer: GFTokenizer,
        images: [Data], videos: [Data]
    ) async throws -> (ids: [Int32], media: MediaEmbeddings?) {
        guard !images.isEmpty || !videos.isEmpty else { return (promptIDs, nil) }
        guard visionAvailable, let encodeImage else {
            throw ServerRequestError.unsupportedOperation(
                "the served model has no vision install (TT-148)")
        }
        if !videos.isEmpty, encodeVideo == nil {
            throw ServerRequestError.unsupportedOperation(
                "the served model does not support video input (TT-148)")
        }
        func tokenID(_ token: String) throws -> Int32 {
            guard let id = tokenizer.tokenizer.convertTokenToId(token) else {
                throw ServerRequestError.invalid(
                    message: "the tokenizer has no \(token) token",
                    param: "messages", code: "invalid_media")
            }
            return Int32(id)
        }
        let startID = tokenizer.tokenizer.convertTokenToId("<|vision_start|>").map(Int32.init)
        let endID = tokenizer.tokenizer.convertTokenToId("<|vision_end|>").map(Int32.init)
        let imagePadID = images.isEmpty ? nil : try tokenID(imagePadToken)
        let videoPadID = videos.isEmpty ? nil : try tokenID(videoPadToken)

        let encodedImages = try images.map { try encodeImage($0) }
        var encodedVideos: [EncodedVideo] = []
        if let encodeVideo {
            for video in videos { encodedVideos.append(try await encodeVideo(video)) }
        }

        var out: [Int32] = []
        out.reserveCapacity(promptIDs.count)
        var blocks: [MediaEmbeddings.Block] = []
        var imageIndex = 0
        var videoIndex = 0
        var index = 0
        while index < promptIDs.count {
            let isWrappedMarker: Bool =
                if let startID, let endID {
                    promptIDs[index] == startID && index + 2 < promptIDs.count
                        && promptIDs[index + 2] == endID
                        && (promptIDs[index + 1] == imagePadID
                            || promptIDs[index + 1] == videoPadID)
                } else {
                    false
                }
            let isBareImageMarker =
                startID == nil && imagePadID != nil && promptIDs[index] == imagePadID
            guard isWrappedMarker || isBareImageMarker else {
                out.append(promptIDs[index])
                index += 1
                continue
            }
            if isBareImageMarker, let imagePadID {
                guard imageIndex < encodedImages.count else {
                    throw ServerRequestError.invalid(
                        message: "prompt has more image placeholders than images",
                        param: "messages", code: "invalid_media")
                }
                let image = encodedImages[imageIndex]
                imageIndex += 1
                blocks.append(
                    MediaEmbeddings.Block(
                        startPosition: out.count,
                        hiddenSize: image.hiddenSize, rows: image.rows))
                out.append(contentsOf: Array(repeating: imagePadID, count: image.tokenCount))
                index += 1
                continue
            }
            guard let startID, let endID else { continue }
            if let imagePadID, promptIDs[index + 1] == imagePadID {
                guard imageIndex < encodedImages.count else {
                    throw ServerRequestError.invalid(
                        message: "prompt has more image placeholders than images",
                        param: "messages", code: "invalid_media")
                }
                let image = encodedImages[imageIndex]
                imageIndex += 1
                out.append(startID)
                blocks.append(
                    MediaEmbeddings.Block(
                        startPosition: out.count,
                        hiddenSize: image.hiddenSize, rows: image.rows))
                out.append(contentsOf: Array(repeating: imagePadID, count: image.tokenCount))
                out.append(endID)
            } else if let videoPadID {
                guard videoIndex < encodedVideos.count else {
                    throw ServerRequestError.invalid(
                        message: "prompt has more video placeholders than videos",
                        param: "messages", code: "invalid_media")
                }
                let video = encodedVideos[videoIndex]
                videoIndex += 1
                for group in 0..<video.groupCount {
                    let timestamp = String(
                        format: "<%.1f seconds>", video.timestamps[group])
                    out.append(contentsOf: tokenizer.encode(timestamp, addBOS: false))
                    out.append(startID)
                    let rowBase = group * video.frameTokenCount * video.hiddenSize
                    let rowEnd = rowBase + video.frameTokenCount * video.hiddenSize
                    blocks.append(
                        MediaEmbeddings.Block(
                            startPosition: out.count, hiddenSize: video.hiddenSize,
                            rows: Array(video.rows[rowBase..<rowEnd])))
                    out.append(
                        contentsOf: Array(
                            repeating: videoPadID, count: video.frameTokenCount))
                    out.append(endID)
                }
            }
            index += 3
        }
        guard imageIndex == images.count, videoIndex == videos.count else {
            throw ServerRequestError.invalid(
                message: "prompt has fewer media placeholders than media",
                param: "messages", code: "invalid_media")
        }
        return (out, blocks.isEmpty ? nil : MediaEmbeddings(blocks: blocks))
    }
}

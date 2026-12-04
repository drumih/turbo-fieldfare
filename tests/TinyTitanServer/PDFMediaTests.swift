import CoreGraphics
import Foundation
import ImageIO
import Testing
@testable import TinyTitanCore
@testable import TinyTitanLib
@testable import TinyTitanServerCore

@Suite("PDF media")
struct PDFMediaTests {
    /// An N-page PDF of solid red 200×200 pages.
    private func pdf(pages: Int) throws -> Data {
        let output = NSMutableData()
        guard let consumer = CGDataConsumer(data: output as CFMutableData) else {
            throw PDFPageRenderer.Failure.invalid("no consumer")
        }
        var mediaBox = CGRect(x: 0, y: 0, width: 200, height: 200)
        guard let context = CGContext(consumer: consumer, mediaBox: &mediaBox, nil) else {
            throw PDFPageRenderer.Failure.invalid("no context")
        }
        for _ in 0..<pages {
            context.beginPDFPage(nil)
            context.setFillColor(CGColor(red: 1, green: 0, blue: 0, alpha: 1))
            context.fill(mediaBox)
            context.endPDFPage()
        }
        context.closePDF()
        return output as Data
    }

    @Test func theRendererProducesOneHighResolutionPageImage() throws {
        let pages = try PDFPageRenderer.pageImages(data: try pdf(pages: 2))
        #expect(pages.count == 2)
        for page in pages {
            let source = try #require(CGImageSourceCreateWithData(page as CFData, nil))
            let image = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
            #expect(max(image.width, image.height) == 3_840)
        }
    }

    @Test func aPDFFilePartBecomesOneImagePerPage() throws {
        let encoded = try pdf(pages: 3).base64EncodedString()
        let request: [String: Any] = [
            "model": "m",
            "messages": [
                [
                    "role": "user",
                    "content": [
                        ["type": "file", "file_data": "data:application/pdf;base64,\(encoded)"]
                    ],
                ]
            ],
        ]
        let decoded = try JSONDecoder().decode(
            OpenAIChatRequest.self,
            from: try JSONSerialization.data(withJSONObject: request))
        let validated = try OpenAIRequestValidator.validate(decoded, modelID: "m")
        #expect(validated.images.count == 3)
        #expect(validated.messages.first?.parts == [.image, .image, .image])
    }

    @Test func anAnthropicDocumentBecomesPageImages() throws {
        let encoded = try pdf(pages: 1).base64EncodedString()
        let json = """
            {"model":"m","max_tokens":16,"messages":[{"role":"user","content":[
              {"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"\(encoded)"}}
            ]}]}
            """
        let request = try JSONDecoder().decode(
            AnthropicMessagesRequest.self, from: Data(json.utf8))
        let chat = try AnthropicMapper.chatRequest(request)
        let validated = try OpenAIRequestValidator.validate(chat, modelID: "m")
        #expect(validated.images.count == 1)
    }

    @Test func aResponsesInputFileBecomesPageImages() throws {
        let encoded = try pdf(pages: 2).base64EncodedString()
        let request: [String: Any] = [
            "model": "m",
            "input": [
                [
                    "role": "user",
                    "content": [
                        [
                            "type": "input_file", "filename": "pages.pdf",
                            "file_data": "data:application/pdf;base64,\(encoded)",
                        ]
                    ],
                ]
            ],
        ]
        let decoded = try JSONDecoder().decode(
            ResponsesAPIRequest.self,
            from: try JSONSerialization.data(withJSONObject: request))
        let chat = try ResponsesAPIMapper.chatRequest(decoded)
        let validated = try OpenAIRequestValidator.validate(chat, modelID: "m")
        #expect(validated.images.count == 2)
    }

    @Test func aFileIDIsRefused() throws {
        let json = """
            {"model":"m","messages":[{"role":"user","content":[
              {"type":"file","file_id":"file-123"}
            ]}]}
            """
        let request = try JSONDecoder().decode(
            OpenAIChatRequest.self, from: Data(json.utf8))
        #expect(throws: ServerRequestError.self) {
            try OpenAIRequestValidator.validate(request, modelID: "m")
        }
    }
}

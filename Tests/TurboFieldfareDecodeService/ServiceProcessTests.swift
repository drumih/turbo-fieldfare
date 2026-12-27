import Foundation
import Testing
import TurboFieldfareDecodeProtocol

/// The built service over its socket, without a model.
@Suite(.serialized) struct ServiceProcessTests {
    private static var executable: URL? {
        // The test bundle sits beside the products it was built with.
        let products = Bundle.allBundles.map(\.bundleURL)
            .filter { $0.pathExtension == "xctest" }.map { $0.deletingLastPathComponent() }
        return (products + [URL(fileURLWithPath: ".build/debug")])
            .map { $0.appendingPathComponent("TurboFieldfareDecodeService") }
            .first { FileManager.default.isExecutableFile(atPath: $0.path) }
    }

    private func withService(
        _ body: (_ input: FileHandle, _ output: FileHandle) throws -> Void
    ) async throws {
        let path = "/private/tmp/tf-service-\(UUID().uuidString.prefix(8)).sock"
        let service = Process()
        service.executableURL = try #require(Self.executable)
        service.arguments = ["--socket", path]
        try service.run()
        defer {
            if service.isRunning { service.terminate() }
            unlink(path)
        }
        let deadline = ContinuousClock.now + .seconds(30)
        var connected: (input: FileHandle, output: FileHandle)?
        while connected == nil, ContinuousClock.now < deadline {
            connected = try? DecodeUnixSocket.connect(path: path)
            if connected == nil { try await Task.sleep(for: .milliseconds(20)) }
        }
        let connection = try #require(connected)
        try body(connection.input, connection.output)
        try? connection.input.close()
        try? connection.output.close()
        while service.isRunning, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(!service.isRunning, "the service outlived its app")
        #expect(!FileManager.default.fileExists(atPath: path))
    }

    /// The end of the stream is all a killed app leaves.
    @Test func theServiceEndsAndRemovesItsSocketWhenTheAppDisappears() async throws {
        try await withService { _, _ in }
    }

    @Test func shutdownEndsTheService() async throws {
        try await withService { input, _ in
            try input.write(contentsOf: DecodeFrameCodec.encode(DecodeServiceCommand.shutdown))
        }
    }

    /// A negative count used to crash the service, and the model with it.
    @Test func aCountTheAppCannotChooseIsRefusedAndTheServiceGoesOn() async throws {
        try await withService { input, output in
            func ask(_ request: DecodeChatSlotsRequest) throws -> DecodeServiceEvent {
                try input.write(contentsOf: DecodeFrameCodec.encode(DecodeServiceCommand.chatSlots(request)))
                return try DecodeFrameCodec.read(DecodeServiceEvent.self, from: output)
            }
            #expect(try ask(DecodeChatSlotsRequest(count: 4)).chatSlots?.limit == 4)
            let refused = try ask(DecodeChatSlotsRequest(count: -1))
            #expect(refused.kind == .failed)
            #expect(refused.chatSlots?.limit == 4)
            let off = try ask(DecodeChatSlotsRequest(count: 0))
            #expect(off.kind == .chatSlots)
            #expect(off.chatSlots?.limit == 0)

            // A load that fails answers with what is still saved: nothing.
            let load = DecodeLoadRequest(modelPath: "/private/tmp/no-model-\(UUID())",
                                         maxContextTokens: 4_096, chatSlotCount: 2)
            try input.write(contentsOf: DecodeFrameCodec.encode(DecodeServiceCommand.load(load)))
            let failed = try DecodeFrameCodec.read(DecodeServiceEvent.self, from: output)
            #expect(failed.kind == .failed)
            #expect(failed.chatSlots?.limit == 2)
            #expect(failed.chatSlots?.chats == 0)
        }
    }
}

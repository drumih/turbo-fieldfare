import Testing
import TinyTitanCore
@testable import TinyTitanCLICore

@Suite struct GoldenCaptureArgsTests {
    @Test func cliPreservesOrderedIDsAndRejectsNegativeInput() throws {
        let args = try Args.parse([
            "--model", "fixture", "--prompt-ids", "9,2,9,0",
            "--capture-manifest", "capture.json", "--capture-source-revision", "abc",
        ])
        #expect(args.promptIDs == [9, 2, 9, 0])
        #expect(throws: GoldenCaptureError.self) {
            _ = try Args.parse(["--model", "fixture", "--prompt-ids", "1,-1"])
        }
    }
}

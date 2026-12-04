import Foundation
import Testing
@testable import TinyTitanCLICore
import TinyTitanCore

/// `--reasoning-effort` is a request to think: on a card whose default effort
/// is published (Qwen 4's high) it must not require a redundant `--thinking on`.
/// An explicit `--thinking off` beside it is still a conflict.
@Suite("CLI reasoning arguments")
struct ReasoningArgsTests {
    private func parse(_ extra: [String]) throws -> Args {
        try Args.parse(["--model", "fixture", "--prompt", "x"] + extra)
    }

    @Test func effortAloneTurnsThinkingOn() throws {
        let args = try parse(["--reasoning-effort", "high"])
        #expect(args.thinkingMode == .on)
        #expect(args.reasoningEffort == .high)
        #expect(args.thinkingExplicit)
    }

    @Test func explicitOffWithEffortIsRefused() throws {
        #expect(throws: ArgsError.self) {
            _ = try parse(["--thinking", "off", "--reasoning-effort", "high"])
        }
    }
}

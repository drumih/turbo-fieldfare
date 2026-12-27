import Foundation
import Synchronization
import Testing
@testable import TurboFieldfareDecodeService

@Suite struct ServiceExitTests {
    /// Without the forced exit a service whose app was killed mid-answer kept
    /// the model and the saved chats until that answer ended.
    @Test(.timeLimit(.minutes(1)))
    func workIsCancelledFirstAndTheProcessEndsEvenIfItNeverUnwinds() async throws {
        let events = Mutex<[String]>([])
        let (stream, done) = AsyncStream.makeStream(of: Void.self)
        let exit = ServiceExit(grace: .milliseconds(20), cancelWork: {
            events.withLock { $0.append("cancel") }
        }, releaseTraces: {
            events.withLock { $0.append("release") }
        }, exitNow: {
            events.withLock { $0.append("exit") }
            done.finish()
        })
        exit.appIsGone()
        #expect(events.withLock { $0.first } == "cancel")
        for await _ in stream {}
        #expect(events.withLock { $0 } == ["cancel", "release", "exit"])
    }
}

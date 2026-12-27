import Foundation

/// Ends the service once the app is gone.
///
/// The app disappearing only closes the command stream. A turn, a replay or a
/// load that was already running would carry on to its end, and until then the
/// process holds the model and every chat it saved on SSD.
final class ServiceExit: Sendable {
    /// Long enough for a cancelled turn to unwind and exit the ordinary way.
    static let defaultGrace = Duration.seconds(1)

    private let grace: Duration
    private let cancelWork: @Sendable () -> Void
    private let releaseTraces: @Sendable () -> Void
    private let exitNow: @Sendable () -> Void

    init(grace: Duration = defaultGrace,
         cancelWork: @escaping @Sendable () -> Void,
         releaseTraces: @escaping @Sendable () -> Void,
         exitNow: @escaping @Sendable () -> Void) {
        self.grace = grace
        self.cancelWork = cancelWork
        self.releaseTraces = releaseTraces
        self.exitNow = exitNow
    }

    /// Called from the input thread, which no running command can block.
    func appIsGone() {
        cancelWork()
        let (releaseTraces, exitNow) = (releaseTraces, exitNow)
        DispatchQueue.global(qos: .userInitiated).asyncAfter(
            deadline: .now() + .milliseconds(Int(grace / .milliseconds(1)))) {
                // A forced exit runs no `defer`.
                releaseTraces()
                exitNow()
            }
    }
}

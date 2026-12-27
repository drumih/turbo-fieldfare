import Darwin
import Foundation
import Synchronization
import Testing
import TurboFieldfareDecodeProtocol
@testable import TurboFieldfareAppCore

@Suite struct DecodeServiceLeftoversTests {
    private static let dead: pid_t = 4_242
    private static let alive: pid_t = 4_243

    private struct Fixture {
        // Short: a socket path has a hard length limit.
        let root = URL(fileURLWithPath: "/private/tmp/tf-left-\(UUID().uuidString.prefix(8))")
        var sweeper = DecodeServiceLeftovers()

        init() throws {
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            sweeper.temporaryDirectory = root
            sweeper.socketDirectory = root
            sweeper.isRunning = { $0 != DecodeServiceLeftoversTests.dead }
            sweeper.listJobs = { [] }
            sweeper.removeJob = { _ in }
        }

        func write(_ name: String) throws {
            try Data("x".utf8).write(to: root.appendingPathComponent(name))
        }

        func socket(_ name: String) throws {
            let descriptor = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
            defer { close(descriptor) }
            var address = sockaddr_un()
            address.sun_family = sa_family_t(AF_UNIX)
            let path = root.appendingPathComponent(name).path
            withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: path.utf8.prefix(103)) }
            let bound = withUnsafePointer(to: &address) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    bind(descriptor, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
                }
            }
            #expect(bound == 0)
        }

        var names: Set<String> {
            get throws { Set(try FileManager.default.contentsOfDirectory(atPath: root.path)) }
        }
    }

    private static func name(_ app: pid_t, uid: uid_t = getuid()) -> String {
        "\(uid).\(app).\(UUID().uuidString.lowercased())"
    }

    @Test func onlyJobsOfDeadAppsAreRemoved() throws {
        var fixture = try Fixture()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let prefix = DecodeServiceLeftovers.jobPrefix
        let abandoned = prefix + Self.name(Self.dead)
        let others = [
            prefix + Self.name(Self.alive), prefix + Self.name(Self.dead, uid: getuid() + 1),
            prefix + "\(getuid()).\(Self.dead)", prefix + "x.y.z", prefix,
            prefix + "\(getuid()).-1.\(UUID())", "com.example.\(Self.dead)",
        ]
        let removed = Mutex<[String]>([])
        fixture.sweeper.listJobs = { others + [abandoned] }
        fixture.sweeper.removeJob = { label in removed.withLock { $0.append(label) } }
        #expect(fixture.sweeper.sweep() == .init(services: 1))
        #expect(removed.withLock { $0 } == [abandoned])
    }

    @Test func leftoverFilesGoAndEverythingElseStays() throws {
        let fixture = try Fixture()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let (job, socket) = (DecodeServiceLeftovers.jobPrefix, DecodeServiceLeftovers.socketPrefix)
        try fixture.write(job + Self.name(Self.dead) + ".plist")
        try fixture.socket(socket + Self.name(Self.dead) + ".sock")
        let live = (job + Self.name(Self.alive) + ".plist", socket + Self.name(Self.alive) + ".sock")
        try fixture.write(live.0)
        try fixture.socket(live.1)
        // The right name on something that is not a socket is not ours.
        let impostor = socket + Self.name(Self.dead) + ".sock"
        try fixture.write(impostor)
        try fixture.write("notes.plist")
        #expect(fixture.sweeper.sweep() == .init(files: 2))
        #expect(try fixture.names == [live.0, live.1, impostor, "notes.plist"])
    }

    @Test func aFailureIsReportedAndTheRestStillRuns() throws {
        var fixture = try Fixture()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        fixture.sweeper.listJobs = { throw POSIXError(.EPERM) }
        try fixture.write(DecodeServiceLeftovers.jobPrefix + Self.name(Self.dead) + ".plist")
        let report = fixture.sweeper.sweep()
        #expect(report.files == 1)
        #expect(report.failures.count == 1)
        #expect(!report.isEmpty)
    }

    /// An app that dies between launching a service and connecting to it leaves
    /// nobody to tell that service to stop.
    @Test func aServiceNobodyConnectsToStopsWaiting() throws {
        let path = "/private/tmp/tf-wait-\(UUID().uuidString.prefix(8)).sock"
        let started = ContinuousClock.now
        #expect(throws: POSIXError(.ETIMEDOUT)) {
            try DecodeUnixSocket.listenAndAccept(path: path, timeout: .milliseconds(200))
        }
        #expect(ContinuousClock.now - started < .seconds(10))
        #expect(!FileManager.default.fileExists(atPath: path))
    }

    @Test func labelsAreReadFromWhatLaunchctlPrints() {
        let list = "PID\tStatus\tLabel\n-\t0\tcom.apple.one\n812\t-9\tcom.turbofieldfare.decode.x\n"
        #expect(DecodeServiceLeftovers.labels(inList: list)
            == ["Label", "com.apple.one", "com.turbofieldfare.decode.x"])
    }
}

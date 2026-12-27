import Darwin
import Foundation
import TurboFieldfare

/// Removes what a killed app or decode service left behind.
///
/// Saved chats themselves need no removal: their files have no name on disk, so
/// the system frees them with the process. What can remain is a service whose
/// app died, and small named files from the moments before a cleanup ran.
/// Anything belonging to an app that is still running is left alone.
public struct DecodeServiceLeftovers {
    static let jobPrefix = "com.turbofieldfare.decode."
    static let socketPrefix = "turbofieldfare-decode-"

    public struct Report: Equatable, Sendable {
        public var services = 0
        public var files = 0
        public var failures: [String] = []

        public var isEmpty: Bool { services == 0 && files == 0 && failures.isEmpty }
    }

    var temporaryDirectory = FileManager.default.temporaryDirectory
    var socketDirectory = URL(fileURLWithPath: "/private/tmp", isDirectory: true)
    var userID = getuid()
    var isRunning: (pid_t) -> Bool = { kill($0, 0) == 0 || errno != ESRCH }
    var listJobs: () throws -> [String] = Self.launchdJobs
    var removeJob: (String) throws -> Void = Self.bootOut

    public init() {}

    public func sweep() -> Report {
        var report = Report()
        do {
            for label in try listJobs()
            where isAbandoned(label, prefix: Self.jobPrefix, suffix: "") {
                do {
                    try removeJob(label)
                    report.services += 1
                } catch { report.failures.append("service: \(error)") }
            }
        } catch { report.failures.append("service list: \(error)") }
        removeFiles(in: socketDirectory, prefix: Self.socketPrefix, suffix: ".sock",
                    type: S_IFSOCK, report: &report)
        removeFiles(in: temporaryDirectory, prefix: Self.jobPrefix, suffix: ".plist",
                    type: S_IFREG, report: &report)
        do {
            report.files += try KVPrefixSnapshotFile.sweepAbandoned(in: temporaryDirectory)
        } catch { report.failures.append("saved chats: \(error)") }
        return report
    }

    private func removeFiles(in directory: URL, prefix: String, suffix: String,
                             type: mode_t, report: inout Report) {
        do {
            for name in try FileManager.default.contentsOfDirectory(atPath: directory.path)
            where isAbandoned(name, prefix: prefix, suffix: suffix) {
                let path = directory.appendingPathComponent(name).path
                var info = stat()
                guard lstat(path, &info) == 0, info.st_mode & S_IFMT == type,
                      info.st_uid == userID else { continue }
                if unlink(path) == 0 {
                    report.files += 1
                } else if errno != ENOENT {
                    report.failures.append("unlink: errno \(errno)")
                }
            }
        } catch { report.failures.append("directory: \(error)") }
    }

    /// Names are `<prefix><uid>.<app pid>.<uuid><suffix>`. Anything else is not
    /// ours to touch.
    func isAbandoned(_ name: String, prefix: String, suffix: String) -> Bool {
        guard name.hasPrefix(prefix), name.hasSuffix(suffix) else { return false }
        let parts = name.dropFirst(prefix.count).dropLast(suffix.count)
            .split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 3, uid_t(parts[0]) == userID,
              let app = pid_t(parts[1]), app > 0,
              UUID(uuidString: String(parts[2])) != nil else { return false }
        return !isRunning(app)
    }

    struct LaunchctlFailure: Error, CustomStringConvertible {
        let status: Int32
        var description: String { "launchctl exited with status \(status)" }
    }

    private static func launchctl(_ arguments: [String]) throws -> Data {
        let process = Process()
        let output = Pipe()
        process.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        process.arguments = arguments
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        try process.run()
        let data = try output.fileHandleForReading.readToEnd() ?? Data()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            throw LaunchctlFailure(status: process.terminationStatus)
        }
        return data
    }

    private static func launchdJobs() throws -> [String] {
        labels(inList: String(decoding: try launchctl(["list"]), as: UTF8.self))
    }

    /// `launchctl list` prints pid, status and label, separated by tabs.
    static func labels(inList list: String) -> [String] {
        list.split(separator: "\n")
            .compactMap { $0.split(separator: "\t").last.map(String.init) }
    }

    private static func bootOut(_ label: String) throws {
        _ = try launchctl(["bootout", "gui/\(getuid())/\(label)"])
    }
}

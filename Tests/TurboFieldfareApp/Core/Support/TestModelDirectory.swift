import Foundation

/// A stand-in model folder that exists and is empty.
///
/// The app measures its model folder on the main thread. Tests that passed the
/// user's whole temporary directory made every other test wait for that walk,
/// and timed out once it held enough files.
enum TestModelDirectory {
    static let empty: URL = {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("turbofieldfare-tests-empty-model", isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        } catch {
            fatalError("could not create the empty test model folder: \(error)")
        }
        return url
    }()
}

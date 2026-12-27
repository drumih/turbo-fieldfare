import TurboFieldfareAppCore

/// The words of Settings > Keep Recent Chats on SSD.
@MainActor public enum ChatSlotPresentation {
    public static func option(count: Int) -> String {
        count == 0 ? "Off" : "\(count) chats, up to \(AppChatSlotOption.maximumGB(for: count)) GB"
    }

    public static func usage(_ status: AppChatSlotStatus) -> String {
        guard status.chats > 0 else { return "Nothing saved" }
        let chats = status.chats == 1 ? "1 chat" : "\(status.chats) chats"
        return "Saved: \(chats), \(MetricFormat.storage(UInt64(status.bytes)))"
    }

    /// The code stays in the sentence: it is what a report needs to name.
    public static func problem(_ status: AppChatSlotStatus) -> String? {
        switch status.problem {
        case nil: nil
        case "low-disk": "Chats are not being saved: the disk needs about 11 GB free."
        case "no-room": "The last chat was not saved: it is larger than this limit."
        case let code?: "Chats are not being saved right now (\(code)). Everything else works."
        }
    }
}

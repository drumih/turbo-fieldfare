import Testing
import TurboFieldfareAppCore
@testable import TurboFieldfareMacPresentation

@Suite @MainActor struct ChatSlotPresentationTests {
    @Test func usageCountsChatsAndSpace() {
        #expect(ChatSlotPresentation.usage(AppChatSlotStatus()) == "Nothing saved")
        #expect(ChatSlotPresentation.usage(AppChatSlotStatus(chats: 1, bytes: 1 << 30)).hasPrefix("Saved: 1 chat, "))
        #expect(ChatSlotPresentation.usage(AppChatSlotStatus(chats: 3, bytes: 1 << 30)).hasPrefix("Saved: 3 chats, "))
    }

    @Test func everyOptionSaysHowMuchSpaceItCanUse() {
        #expect(AppChatSlotOption.allowedCounts.map(ChatSlotPresentation.option)
            == ["Off", "2 chats, up to 2 GB", "4 chats, up to 4 GB", "8 chats, up to 8 GB"])
    }

    @Test func aProblemIsShownOnlyWhenThereIsOne() {
        #expect(ChatSlotPresentation.problem(AppChatSlotStatus(chats: 1)) == nil)
        #expect(ChatSlotPresentation.problem(AppChatSlotStatus(problem: "disk-full"))?.contains("disk-full") == true)
    }

    @Test func aFullDiskAndAnOversizedChatAreExplainedInWords() {
        #expect(ChatSlotPresentation.problem(AppChatSlotStatus(problem: "low-disk"))?.contains("11 GB free") == true)
        #expect(ChatSlotPresentation.problem(AppChatSlotStatus(problem: "no-room"))?.contains("larger than this limit") == true)
    }
}

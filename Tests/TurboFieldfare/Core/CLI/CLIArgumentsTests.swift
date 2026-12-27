import Testing
import TurboFieldfare
@testable import TurboFieldfareCLICore

@Suite struct CLIArgumentsTests {
    @Test func defaultsUseProductionGenerationValues() throws {
        let arguments = try Args.parse(["--model", "m.gturbo", "--prompt", "hi"])
        #expect(arguments.model == "m.gturbo")
        #expect(arguments.prompt == "hi")
        #expect(arguments.messagesFile == nil)
        #expect(arguments.maxNew == 1_024)
        // 8K as of 2026-08-17, so an image and its prompt fit without anyone
        // passing --max-context.
        #expect(arguments.maxContext == 8192)
        #expect(arguments.temperature == 0.2)
        #expect(arguments.topK == 64)
        #expect(arguments.topP == 0.95)
        #expect(arguments.repetitionPenalty == 1)
        #expect(arguments.seed == nil)
        #expect(arguments.stops.isEmpty)
        #expect(!arguments.quiet)
        #expect(arguments.earlyExpertRead == .off)
        #expect(Args.usage.contains("off, router or fitted (default off)"))

        let runtime = try arguments.resolvedRuntimeConfiguration(forceLogitsHead: false)
        #expect(runtime == RuntimeConfiguration.production)
    }

    /// `auto` only resolves a size where a chunked prefill will run at it.
    /// Under `--prefill off` the config is `.off` and the size is inert, and an
    /// image turn there is coerced to the runtime's own chunked default, so the
    /// resolved number would be announced on stderr and then used by nothing.
    @Test(arguments: [
        (prefill: "on", auto: true, resolves: true),
        (prefill: "off", auto: true, resolves: false),
        (prefill: "on", auto: false, resolves: false),
        (prefill: "off", auto: false, resolves: false),
    ])
    func autoResolvesOnlyWhenChunkedPrefillWillRun(
        testCase: (prefill: String, auto: Bool, resolves: Bool)
    ) throws {
        let arguments = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--prefill", testCase.prefill,
            "--prefill-chunk-tokens", testCase.auto ? "auto" : "64",
        ])
        #expect(arguments.prefillChunkTokensAuto == testCase.auto)
        #expect(arguments.resolvesPrefillChunkAuto == testCase.resolves)
    }

    /// A repeated `--prefill-chunk-tokens` is last-one-wins in both orderings.
    /// Without the clear on the integer branch, `auto` survives a later
    /// explicit size and the run resolves its own size over the one asked for.
    @Test func lastPrefillChunkTokensFlagWinsInBothOrderings() throws {
        let explicitLast = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--prefill-chunk-tokens", "auto",
            "--prefill-chunk-tokens", "64",
        ])
        #expect(explicitLast.prefillChunkTokens == 64)
        #expect(explicitLast.prefillChunkTokensAuto == false)
        #expect(explicitLast.resolvesPrefillChunkAuto == false)

        let autoLast = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--prefill-chunk-tokens", "64",
            "--prefill-chunk-tokens", "auto",
        ])
        #expect(autoLast.prefillChunkTokensAuto)
        #expect(autoLast.resolvesPrefillChunkAuto)
    }

    @Test func generationOptionsParseAndStopsRepeat() throws {
        let arguments = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--max-new", "32", "--max-context", "512",
            "--temperature", "0", "--top-k", "40", "--top-p", "0.95",
            "--repetition-penalty", "1.1", "--seed", "42",
            "--stop", "A", "--stop", "B", "--quiet",
        ])
        #expect(arguments.maxNew == 32)
        #expect(arguments.maxContext == 512)
        #expect(arguments.temperature == 0)
        #expect(arguments.topK == 40)
        #expect(arguments.topP == 0.95)
        #expect(arguments.repetitionPenalty == 1.1)
        #expect(arguments.seed == 42)
        #expect(arguments.stops == ["A", "B"])
        #expect(arguments.quiet)
    }

    @Test func topKZeroRequiresTopPToBeDisabled() throws {
        let disabled = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--top-k", "0", "--top-p", "1",
        ])
        #expect(disabled.topK == nil)
        #expect(disabled.topP == 1)

        #expect(throws: ArgsError.self) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi", "--top-k", "0",
            ])
        }
    }

    @Test func topKAboveKernelLimitRejected() {
        #expect(throws: ArgsError.invalidValue(flag: "--top-k", value: "257")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi", "--top-k", "257",
            ])
        }
    }

    @Test func helpListsExactlyThePublicOptions() {
        let expected: Set<String> = [
            "--model", "--prompt", "--messages-file", "--max-new", "--max-context",
            "--temperature", "--top-k", "--top-p", "--repetition-penalty",
            "--seed", "--stop", "--quiet", "--expert-cache-slots",
            "--expert-cache-policy", "--prefill", "--prefill-chunk-tokens",
            "--rdadvise", "--early-expert-read", "--help",
            "--chat-prompt", "--image", "--vision-pack", "--vision-residency",
        ]
        let words = Args.usage.split { $0.isWhitespace || $0 == "(" || $0 == ")" }
        let options = Set(words.map(String.init).filter { $0.hasPrefix("--") })
        #expect(options == expected)
    }

    @Test func runtimeOptionsReachTypedConfiguration() throws {
        let arguments = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--expert-cache-slots", "24",
            "--expert-cache-policy", "lru",
            "--prefill", "off",
            "--prefill-chunk-tokens", "64",
            "--rdadvise", "adaptive",
            "--early-expert-read", "off",
        ])

        #expect(arguments.expertCacheSlots == 24)
        #expect(arguments.expertCachePolicy == .lru)
        #expect(arguments.prefillPolicy == .off)
        #expect(arguments.prefillChunkTokens == 64)
        #expect(arguments.rdadvisePolicy == .adaptive)
        #expect(arguments.earlyExpertRead == .off)

        let runtime = try arguments.resolvedRuntimeConfiguration(forceLogitsHead: true)
        #expect(runtime.expertCacheSlots == 24)
        #expect(runtime.modelExpertCachePolicy == .lru)
        #expect(runtime.prefillPolicy == .off)
        #expect(runtime.prefillChunkTokens == 64)
        #expect(runtime.rdadvisePolicy == .adaptive)
        #expect(runtime.earlyExpertRead == .off)
        #expect(runtime.headPath == .logits)
    }

    @Test func everySupportedRuntimeOptionParses() throws {
        for value in RuntimeConfiguration.allowedExpertCacheSlots {
            let prefill = value < RuntimeConfiguration.minimumExpertCacheSlotsForChunkedPrefill
                ? "off" : "on"
            let arguments = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi",
                "--expert-cache-slots", "\(value)",
                "--prefill", prefill,
            ])
            #expect(arguments.expertCacheSlots == value)
        }
        for value in RuntimeConfiguration.allowedPrefillChunkTokens {
            let arguments = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi",
                "--prefill-chunk-tokens", "\(value)",
            ])
            #expect(arguments.prefillChunkTokens == value)
        }
        for value in ["lfu", "lru"] {
            let arguments = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi",
                "--expert-cache-policy", value,
            ])
            #expect(arguments.expertCachePolicy.rawValue == value)
        }
        for value in ["off", "default", "bounded", "adaptive"] {
            let arguments = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi", "--rdadvise", value,
            ])
            #expect(arguments.rdadvisePolicy.rawValue == value)
        }
        for value in RuntimeEarlyExpertRead.allCases {
            let arguments = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi",
                "--early-expert-read", value.rawValue,
            ])
            #expect(arguments.earlyExpertRead == value)
        }
        #expect(try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi", "--prefill", "on",
        ]).prefillPolicy == .chunked)
        #expect(try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi", "--prefill", "off",
        ]).prefillPolicy == .off)
    }

    @Test func unsupportedRuntimeOptionValuesAreRejected() {
        let invalidValues = [
            ("--expert-cache-slots", "7"),
            ("--expert-cache-policy", "fifo"),
            ("--prefill", "yes"),
            ("--prefill-chunk-tokens", "512"),
            ("--rdadvise", "automatic"),
            ("--early-expert-read", "next-layer"),
        ]
        for (flag, value) in invalidValues {
            #expect(throws: ArgsError.invalidValue(flag: flag, value: value)) {
                _ = try Args.parse([
                    "--model", "m.gturbo", "--prompt", "hi", flag, value,
                ])
            }
        }

        #expect(throws: ArgsError.invalidValue(
            flag: "--expert-cache-slots", value: "8 requires --prefill off")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi",
                "--expert-cache-slots", "8", "--prefill", "on",
            ])
        }
    }

    @Test func programmaticArgumentsCannotReachRuntimePreconditions() {
        var arguments = Args(model: "m.gturbo", prompt: "hi")
        arguments.expertCacheSlots = 7
        #expect(throws: ArgsError.invalidValue(
            flag: "--expert-cache-slots", value: "7")) {
            _ = try arguments.resolvedRuntimeConfiguration(forceLogitsHead: false)
        }

        arguments.expertCacheSlots = RuntimeConfiguration.production.expertCacheSlots
        arguments.prefillChunkTokens = 512
        #expect(throws: ArgsError.invalidValue(
            flag: "--prefill-chunk-tokens", value: "512")) {
            _ = try arguments.resolvedRuntimeConfiguration(forceLogitsHead: false)
        }

        arguments.prefillChunkTokens = RuntimeConfiguration.production.prefillChunkTokens
        arguments.expertCacheSlots = 8
        #expect(throws: ArgsError.invalidValue(
            flag: "--expert-cache-slots", value: "8 requires --prefill off")) {
            _ = try arguments.resolvedRuntimeConfiguration(forceLogitsHead: false)
        }
    }

    @Test func unsupportedSelectorsAreRejected() {
        for flag in ["--runtime-profile", "--experiment-id", "-h"] {
            #expect(throws: ArgsError.unknownFlag(flag)) {
                _ = try Args.parse(["--model", "m.gturbo", "--prompt", "hi", flag])
            }
        }
    }

    @Test func modelAndPromptAreRequired() {
        #expect(throws: ArgsError.requiredMissing("--model")) {
            _ = try Args.parse(["--prompt", "hi"])
        }
        #expect(throws: ArgsError.modeMissing) {
            _ = try Args.parse(["--model", "m.gturbo"])
        }
    }

    @Test func messagesFileSelectsChatMode() throws {
        let arguments = try Args.parse([
            "--model", "m.gturbo", "--messages-file", "chat.json",
        ])
        #expect(arguments.prompt == nil)
        #expect(arguments.messagesFile == "chat.json")
    }

    @Test func promptAndMessagesFileAreMutuallyExclusive() {
        #expect(throws: ArgsError.mutuallyExclusive("--prompt", "--messages-file")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi",
                "--messages-file", "chat.json",
            ])
        }
    }
    @Test func imageChatOptionsPreserveOrderAndResidency() throws {
        let a = try Args.parse([
            "--model", "m.gturbo",
            "--image", "first.png",
            "--chat-prompt", "compare",
            "--image", "second.jpg",
            "--vision-pack", "vision.gturbo",
            "--vision-residency", "keep-ready",
        ])
        #expect(a.chatPrompt == "compare")
        #expect(a.images == ["first.png", "second.jpg"])
        #expect(a.visionPack == "vision.gturbo")
        #expect(a.visionResidency == .keepReady)
    }

    @Test func imagesRejectRawAndMessagesModesButNotACount() {
        #expect(throws: ArgsError.self) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "raw", "--image", "x.png",
            ])
        }
        #expect(throws: ArgsError.self) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--messages-file", "m.json",
                "--image", "x.png",
            ])
        }
        // No fixed image count: what bounds a request is the context, checked
        // against the rendered prompt once token costs are known. The server
        // moved to a context-derived budget and the CLI follows.
        let many = try? Args.parse([
            "--model", "m.gturbo", "--chat-prompt", "x",
            "--image", "1", "--image", "2", "--image", "3",
            "--image", "4", "--image", "5", "--image", "6",
        ])
        #expect(many?.images.count == 6)
    }

    @Test func mutual_exclusion_chatPromptVsMessagesFile() {
        do {
            _ = try Args.parse([
                "--model", "m.gturbo",
                "--chat-prompt", "X",
                "--messages-file", "Y.json",
            ])
            Issue.record("expected ArgsError.mutuallyExclusive")
        } catch let e as ArgsError {
            #expect(e == .mutuallyExclusive("--chat-prompt", "--messages-file"))
        } catch {
            Issue.record("unexpected error: \(error)")
        }
    }

    @Test func mutual_exclusion_promptVsChatPrompt() {
        do {
            _ = try Args.parse([
                "--model", "m.gturbo",
                "--prompt", "X",
                "--chat-prompt", "Y",
            ])
            Issue.record("expected ArgsError.mutuallyExclusive")
        } catch let e as ArgsError {
            #expect(e == .mutuallyExclusive("--prompt", "--chat-prompt"))
        } catch {
            Issue.record("unexpected error: \(error)")
        }
    }

    /// The CLI accepts the checkpoint's whole position range; nothing below
    /// the model ceiling is the CLI's to refuse.
    @Test func maxContextAtModelCeilingAccepted() throws {
        let a = try Args.parse([
            "--model", "m.gturbo",
            "--prompt", "x",
            "--max-context", "262144",
        ])
        #expect(a.maxContext == 262_144)
        #expect(a.maxContext == ArchConfig.gemma4_26B_A4B.maxPositionEmbeddings)
    }

    /// One token past the ceiling is refused at parse time, naming both the
    /// request and the maximum — before the model load that would otherwise
    /// turn it into a KV allocation failure.
    @Test func maxContextAboveModelCeilingRejected() {
        do {
            _ = try Args.parse([
                "--model", "m.gturbo",
                "--prompt", "x",
                "--max-context", "262145",
            ])
            Issue.record("--max-context 262145 was accepted above the model ceiling")
        } catch let error as ArgsError {
            #expect(error == .contextExceedsModel(requested: 262_145, maximum: 262_144))
            #expect(error.description.contains("262145"))
            #expect(error.description.contains("262144"))
        } catch {
            Issue.record("unexpected error: \(error)")
        }
    }

    /// The early-read line reports per decode forward, and precision as the
    /// share of early reads used.
    @Test func earlyExpertReadFooterReportsPerForward() {
        var stats = EarlyExpertReadStats()
        stats.forwards = 4
        stats.misses = 300
        stats.reads = 116
        stats.used = 80
        #expect(earlyExpertReadFooter(stats, guess: .fitted)
                == "[early-read guess=fitted needed/tok=75.00 loaded-early/tok=20.00 reads/tok=29.00 precision=0.690]\n")
        #expect(earlyExpertReadFooter(EarlyExpertReadStats(), guess: .router)
                == "[early-read guess=router needed/tok=n/a loaded-early/tok=n/a reads/tok=n/a precision=n/a]\n")
    }

}

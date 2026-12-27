public enum RuntimeHeadPath: String, Codable, Sendable {
    case fusedRows = "fused-rows"
    case logits
}

public enum RuntimePrefillPolicy: String, Codable, Sendable {
    case off
    case chunked
}

public enum RuntimePrefillAttentionPath: String, Codable, Sendable {
    case causalTiled = "causal-tiled"
    case fullTensorOps2DPreferred = "full-tensorops-2d-preferred"
    case fullTensorOps2DValidityV2 = "full-tensorops-2d-validity-v2"
}

public enum RuntimeExpertCachePolicy: String, Codable, Sendable {
    case lfu
    case lru
}

/// What scores the next layer's experts for the decode early read, or `off`.
/// `router` uses the next layer's own router; `fitted` uses the fitted guess
/// the runtime ships for this model, or the router for a model it ships none
/// for. See `NextLayerExpertPrefetcher`.
public enum RuntimeEarlyExpertRead: String, Codable, Sendable, CaseIterable {
    case off
    case router
    case fitted
}

public struct RuntimeConfiguration: Sendable, Equatable {
    public static let allowedExpertCacheSlots = [8, 16, 24, 32]
    public static let allowedPrefillChunkTokens = PrefillRuntimeConfig.allowedChunkTokens
    public static let minimumExpertCacheSlotsForChunkedPrefill = 16
    /// Early reads per layer when the early read is on. Two by default: with
    /// the fitted guess, a second read was faster than one in every measured
    /// pair on five 8 and 16 GB Macs.
    public static let allowedEarlyExpertReadsPerLayer = Array(1...8)
    public static let defaultEarlyExpertReadsPerLayer = 2
    /// The one rendering shared by every help text and every rejection that
    /// names one of the arrays above, so neither can name a value the guard
    /// does not accept: the hardcoded "32, 64, or 128" outlived the widening of
    /// the allowed set and told users 256 was illegal while the guard accepted
    /// it. It lives here, beside the arrays, because the CLI's usage and the
    /// server's usage and rejections all render the same sets.
    ///
    /// `alsoAccepting` appends parse-level aliases after the integers, so
    /// `--prefill-chunk-tokens` renders "32, 64, 128, 256, or auto". They come
    /// last because they are not members of the array the guards test, and
    /// because the help line's integers are read back by
    /// `usageNamesExactlyTheAllowedValues`.
    public static func allowedValueList(_ values: [Int],
                                        alsoAccepting aliases: [String] = []) -> String {
        let words = values.map(String.init) + aliases
        switch words.count {
        case 0: return ""
        case 1: return words[0]
        case 2: return "\(words[0]) or \(words[1])"
        default:
            return words.dropLast().joined(separator: ", ") + ", or " + words[words.count - 1]
        }
    }

    public let expertCacheSlots: Int
    public let expertCachePolicy: RuntimeExpertCachePolicy
    public let rdadvisePolicy: RDAdvicePolicyMode
    public let prefillPolicy: RuntimePrefillPolicy
    public let prefillChunkTokens: Int
    public let prefillAttentionPath: RuntimePrefillAttentionPath
    public let headPath: RuntimeHeadPath
    public let earlyExpertRead: RuntimeEarlyExpertRead
    /// Used only when `earlyExpertRead` is not `off`.
    /// `TURBO_FIELDFARE_EARLY_EXPERT_READS` overrides it.
    public let earlyExpertReadsPerLayer: Int

    public init(expertCacheSlots: Int = 16,
                expertCachePolicy: RuntimeExpertCachePolicy = .lfu,
                rdadvisePolicy: RDAdvicePolicyMode = .off,
                prefillEnabled: Bool = true,
                prefillChunkTokens: Int = 128,
                prefillAttentionPath: RuntimePrefillAttentionPath = .fullTensorOps2DPreferred,
                forceLogitsHead: Bool = false,
                earlyExpertRead: RuntimeEarlyExpertRead = .off,
                earlyExpertReadsPerLayer: Int = RuntimeConfiguration.defaultEarlyExpertReadsPerLayer) {
        precondition(Self.allowedExpertCacheSlots.contains(expertCacheSlots),
                     "unsupported expert-cache slot count")
        precondition(Self.allowedEarlyExpertReadsPerLayer.contains(earlyExpertReadsPerLayer),
                     "unsupported early reads per layer")
        precondition(Self.allowedPrefillChunkTokens.contains(prefillChunkTokens),
                     "unsupported prefill chunk size")
        self.expertCacheSlots = expertCacheSlots
        self.expertCachePolicy = expertCachePolicy
        self.rdadvisePolicy = rdadvisePolicy
        self.prefillPolicy = prefillEnabled ? .chunked : .off
        self.prefillChunkTokens = prefillChunkTokens
        self.prefillAttentionPath = prefillAttentionPath
        self.headPath = forceLogitsHead ? .logits : .fusedRows
        self.earlyExpertRead = earlyExpertRead
        self.earlyExpertReadsPerLayer = earlyExpertReadsPerLayer
    }

    public static var production: RuntimeConfiguration {
        RuntimeConfiguration()
    }

    public var fp16RingEnabled: Bool { true }
    public var rdadviseEnabled: Bool { rdadvisePolicy != .off }
    public var prefillConfig: PrefillRuntimeConfig {
        switch prefillPolicy {
        case .off:
            return .off
        case .chunked:
            return .production(chunkTokens: prefillChunkTokens)
        }
    }
    public var modelExpertCachePolicy: ExpertCachePolicy {
        expertCachePolicy == .lru ? .lru : .lfu
    }
}

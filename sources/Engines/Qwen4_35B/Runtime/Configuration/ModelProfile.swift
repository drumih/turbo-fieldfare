import Foundation

/// One tuning profile per (model, routed-expert width): everything the
/// runtime chooses for a model that is not architecture -- the expert-cache
/// budget, the prefetch depth, the prefill chunk, the sampling defaults and
/// the kernel switches -- so each install is tuned on its own and a change
/// to one never touches another.
///
/// Resolution order, last wins:
///   1. the family default (`RuntimeConfiguration.decodeTuning`,
///      `GenerationDefaults.forFamily`, the family's chunk);
///   2. the entry for this (modelID, width) in `ModelProfile.table`;
///   3. the environment switches, so an experiment can still override a
///      shipped value without editing the table.
///
/// The table spells every entry out in full, even where it equals the family
/// default, precisely so that editing one row cannot change another. The
/// resolved profile is logged once at load under TINYTITAN_RUNNER_STATS.
public struct ModelProfile: Sendable, Equatable {
    public struct Key: Hashable, Sendable {
        public let modelID: String
        public let weightBits: Int
        public init(_ modelID: String, _ weightBits: Int) {
            self.modelID = modelID
            self.weightBits = weightBits
        }
    }

    public let key: Key
    public let family: ModelFamily
    /// Target bytes for the routed-expert slot cache (before the RAM clamp).
    public var expertCacheBudgetBytes: Int
    /// Speculative expert reads in flight; 0 disables prefetch.
    public var prefetchDepth: Int
    /// Prefill chunk in tokens; nil takes the front end's fallback.
    public var prefillChunkTokens: Int?
    public var sampling: GenerationDefaults.Sampling
    /// One-simdgroup router top-k (both k == 8 and k != 8).
    public var routerTopKSimd: Bool
    /// Simdgroup-per-key sparse decode attention (keep-mask layers only).
    public var attentionSimdPartial: Bool
    /// Fused hyper-connection gates (hyper-connection families only).
    public var hcFused: Bool
    /// GPU-side QSA key selection (sparse-attention families only).
    public var qsaGPUSelect: Bool
    /// Keep the routed-expert cache wired through prefill instead of
    /// unpinning it at prefill start and re-wiring it on the first decode
    /// token. Measured on Qwen3.8 4-bit: the re-wire faults a swapped-out
    /// 12 GiB cache back in, 1.6-4.7 s per request; holding it is a wash on
    /// decode throughput and prefill time. The row carries the measured default
    /// and is the whole decision: the env override that used to force it either
    /// way measured a wash on decode (-0.37%) and is gone, so a row that wires
    /// the cache keeps it wired.
    public var keepExpertCacheWired: Bool

    /// The shipped entries. Measured values, each on its own install.
    public static let table:
        [Key: (
            budget: Int, prefetch: Int, chunk: Int?,
            sampling: GenerationDefaults.Sampling, topKSimd: Bool, attnSimd: Bool,
            hcFused: Bool, qsaSelect: Bool, keepWired: Bool
        )] = [
            // Qwen 4 35B-A3B 4E-16R. The sampling is the checkpoint's own
            // `generation_config.json` and the card's thinking row (temperature
            // 1.0, top-k 20, top-p 0.95); the instruct row lives in
            // `GenerationDefaults.qwen4Instruct`. The budget, prefetch depth and
            // prefill chunk are inherited from the qwen3.8-flash-next 4-bit row
            // (the same Flash graph class) because no install existed when this
            // row was written. TT-149's optimization pass replaces those three
            // with measurements on the real install at
            // `--ram-budget 12G --max-context 262144`.
            Key("qwen4-35b-a3b-4e16r", 4): (
                12 << 30, 1, 2_048,
                GenerationDefaults.Sampling(
                    temperature: 1.0, topK: 20, topP: 0.95),
                true, true, false, false, true
            )
        ]

    /// Environment switches applied last. Read once per process.
    public static let environment = ProcessInfo.processInfo.environment

    public static func resolve(
        modelID: String, family: ModelFamily, weightBits: Int,
        environment env: [String: String] = environment
    ) -> ModelProfile {
        let familyTuning = RuntimeConfiguration.decodeTuning(family: family, weightBits: weightBits)
        var profile = ModelProfile(
            key: Key(modelID, weightBits), family: family,
            expertCacheBudgetBytes: familyTuning.expertCacheBudgetBytes,
            prefetchDepth: familyTuning.prefetchDepth,
            prefillChunkTokens: nil,
            sampling: GenerationDefaults.forFamily(family),
            routerTopKSimd: true, attentionSimdPartial: true,
            hcFused: false, qsaGPUSelect: false,
            keepExpertCacheWired: false)
        if let row = table[profile.key] {
            profile.expertCacheBudgetBytes = row.budget
            profile.prefetchDepth = row.prefetch
            profile.prefillChunkTokens = row.chunk
            profile.sampling = row.sampling
            profile.routerTopKSimd = row.topKSimd
            profile.attentionSimdPartial = row.attnSimd
            profile.hcFused = row.hcFused
            profile.qsaGPUSelect = row.qsaSelect
            profile.keepExpertCacheWired = row.keepWired
        }
        if let v = env["TINYTITAN_ROUTER_TOPK_SIMD"] { profile.routerTopKSimd = v != "0" }
        if let v = env["TINYTITAN_ATTN_SIMD_PARTIAL"] { profile.attentionSimdPartial = v != "0" }
        if let v = env["TINYTITAN_HC_FUSED"] { profile.hcFused = v == "1" }
        if let v = env["TINYTITAN_QSA_GPU_SELECT"] {
            profile.qsaGPUSelect = v == "1" || v == "verify"
        }
        if let v = env["TINYTITAN_PREDICTIVE_PREFETCH"] {
            profile.prefetchDepth = v == "1" ? max(1, profile.prefetchDepth) : 0
        }
        // The ring depth itself has no override: every value but 1 measured a
        // loss (docs/qwen38-prefetch-predictor-study.md, Lever 5/8), so the
        // profile row's depth is the only source.
        return profile
    }

    public static func resolve(identity: ManifestIdentity) -> ModelProfile {
        resolve(modelID: identity.modelID, family: identity.family, weightBits: identity.weightBits)
    }

    /// Whether the table names this install, as opposed to falling back to
    /// its family. Draft-head sidecars and unknown ids fall back.
    public var isTabled: Bool { Self.table[key] != nil }

    /// One line for the log, so a benchmark records what ran.
    public var summary: String {
        "profile model=\(key.modelID) bits=\(key.weightBits) family=\(family.rawValue) "
            + (isTabled ? "tabled" : "family-default") + " "
            + "budget=\(expertCacheBudgetBytes >> 20)MiB prefetch=\(prefetchDepth) "
            + "chunk=\(prefillChunkTokens.map(String.init) ?? "fallback") "
            + "sampling=\(sampling.temperature)/\(sampling.topK)/\(sampling.topP) "
            + "topk_simd=\(routerTopKSimd) attn_simd=\(attentionSimdPartial) "
            + "hc_fused=\(hcFused) qsa_select=\(qsaGPUSelect) keep_wired=\(keepExpertCacheWired)"
    }
}

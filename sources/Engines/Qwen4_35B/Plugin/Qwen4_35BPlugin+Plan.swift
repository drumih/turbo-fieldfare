import Foundation
import TinyTitanCore
import TinyTitanPluginAPI

extension Qwen4Flash35BPlugin {
    /// The plugin's own load plan: the 6.x planner's arithmetic on this
    /// target's copies of the runtime configuration, manifest reader and model
    /// profile, so the plan (slots, tuned budget, prefill chunk, runtime
    /// identity) is the one the session received before the plugin existed.
    /// lint:allow-long the planner is one derivation: architecture, slots from
    /// the budget or the profile, then the runtime it implies.
    static func plan(_ options: SessionBuildOptions, host: HostServices) throws -> EngineLoadPlan {
        let directory = options.modelDirectory
        let loadRuntime = try RuntimeConfiguration(
            forceLogitsHead: true,
            decodeExpertExecution: try RuntimeDecodeExpertExecution.environmentValue(),
            expertIOSynchronization: try RuntimeExpertIOSynchronization.environmentValue(),
            expertIOSubmission: try RuntimeExpertIOSubmission.environmentValue(),
            expertIOTimeline: try RuntimeExpertIOTimeline.environmentValue())
        let slotOverride = ProcessInfo.processInfo.environment["TINYTITAN_EXPERT_CACHE_SLOTS"]
            .flatMap(Int.init)
        let family = try ManifestReader.peekFamily(directoryURL: directory)
        let arch = try ArchConfig.resolved(forFamily: family, directoryURL: directory)
        let identity = try ManifestReader.peekIdentity(directoryURL: directory)
        let profile = ModelProfile.resolve(identity: identity)
        let tunedBudget = RuntimeConfiguration.affordableExpertCacheBudget(
            profile.expertCacheBudgetBytes)
        let manifest = try? ManifestReader.load(directoryURL: directory, expecting: arch)
        let cachePerSlot =
            manifest.map { Double($0.expertStride) * Double($0.arch.numLayers) } ?? 0
        let residentFloor = RuntimeConfiguration.residentFloorBytes(
            residentWeightBytes: manifest?.files["model_weights.bin"].map { Int($0.size) } ?? 0)
        // The RAM target names the whole process, and the KV cache plus the
        // QSA indexer are the two claims that grow with the window rather than
        // with the expert cache. Counting them here is what makes
        // `--ram-budget 12G --max-context 1048576` a footprint the cache
        // derivation actually fits, instead of one it silently overshoots.
        let kvBytes = Self.contextCacheBytes(
            arch: arch, options: options,
            prefillChunk: options.prefillChunkTokens ?? profile.prefillChunkTokens
                ?? RuntimeConfiguration.qwenLongPrefillChunkTokens)
        let budgetFloor = residentFloor + kvBytes
        let appliedSlots = { options.expertCacheSlots ?? slotOverride ?? $0 }
        let derivedSlots: Int
        if let target = options.expertCacheBudgetBytes {
            derivedSlots = RuntimeConfiguration.expertCacheSlotsFitting(
                expertStrideBytes: manifest?.expertStride ?? 0,
                layers: manifest?.arch.numLayers ?? 0, cacheBytes: target - budgetFloor)
            for line in DenseExpertCacheDiagnostics.targetLines(
                targetBytes: target, appliedSlots: appliedSlots(derivedSlots),
                derivedSlots: derivedSlots, cacheBytesPerSlot: cachePerSlot,
                residentFloorBytes: residentFloor, kvBytes: kvBytes)
            {
                host.log(line)
            }
        } else if let manifest {
            derivedSlots = RuntimeConfiguration.expertCacheSlots(
                expertStrideBytes: manifest.expertStride, layers: manifest.arch.numLayers,
                budgetBytes: tunedBudget)
            host.log(
                DenseExpertCacheDiagnostics.profileLine(
                    appliedSlots: appliedSlots(derivedSlots), derivedSlots: derivedSlots,
                    cacheBytesPerSlot: cachePerSlot, residentFloorBytes: residentFloor,
                    kvBytes: kvBytes))
        } else {
            derivedSlots = RuntimeConfiguration.minimumExpertCacheSlots
        }
        let loadSlots = appliedSlots(derivedSlots)
        // This target's own copy of the policy enum; the session's maps across
        // by its raw value.
        let requestedAdvice = options.rdAdvicePolicy.flatMap {
            RDAdvicePolicyMode(rawValue: $0.rawValue)
        }
        let environmentAdvice = ProcessInfo.processInfo.environment["TINYTITAN_RDADVISE_POLICY"]
            .map(RDAdvicePolicyMode.parse)
        let rdAdvice = requestedAdvice ?? environmentAdvice ?? loadRuntime.rdadvisePolicy
        let runtime = try RuntimeConfiguration(
            expertCacheSlots: loadSlots,
            expertCachePolicy: loadRuntime.expertCachePolicy,
            rdadvisePolicy: rdAdvice,
            prefillChunkTokens: options.prefillChunkTokens ?? profile.prefillChunkTokens
                ?? RuntimeConfiguration.qwenLongPrefillChunkTokens,
            prefillAttentionPath: loadRuntime.prefillAttentionPath,
            forceLogitsHead: options.forceLogitsHead,
            decodeExpertExecution: loadRuntime.decodeExpertExecution,
            expertIOSynchronization: loadRuntime.expertIOSynchronization,
            expertIOSubmission: loadRuntime.expertIOSubmission,
            expertIOTimeline: loadRuntime.expertIOTimeline,
            kvCachePrecision: options.kvCachePrecision,
            hostKVWindowTokens: options.hostKVWindowTokens,
            ropeScalingMode: options.ropeScalingMode,
            yarnContextTokens: options.ropeScalingMode == .yarn
                ? options.maxContext : RuntimeConfiguration.defaultYaRNContextTokens)
        var identityParts: [String] = []
        identityParts.append(String(runtime.expertCacheSlots))
        identityParts.append(runtime.expertCachePolicy.rawValue)
        identityParts.append(runtime.rdadvisePolicy.rawValue)
        identityParts.append(runtime.prefillPolicy.rawValue)
        identityParts.append(String(runtime.prefillChunkTokens))
        identityParts.append(runtime.headPath.rawValue)
        identityParts.append(String(runtime.kvCachePrecision.rawValue))
        identityParts.append(runtime.ropeScalingMode.rawValue)
        identityParts.append(String(runtime.yarnContextTokens))
        let runtimeIdentity = identityParts.joined(separator: ":")
        return EngineLoadPlan(
            architecture: arch, expertCacheSlots: loadSlots,
            tunedExpertCacheBudgetBytes: tunedBudget,
            prefillConfiguration: runtime.prefillConfig, fp16RingEnabled: runtime.fp16RingEnabled,
            yarnContextTokens: runtime.yarnContextTokens, runtimeIdentity: runtimeIdentity,
            engineConfiguration: runtime)
    }

    /// The variant's generation loop behind the session's completion stage.
    static func runCompletion(_ request: TinyTitanCore.RawCompletionRequest) async throws
        -> TinyTitanCore.RawDecodeResult
    {
        guard let scratch = request.scratch.payload as? RawCompletionScratch else {
            throw MetalError.invalidState("the Qwen 4 35B completion requires its scratch buffers")
        }
        let result = try await runRawCompletion(
            producer: request.producer, tokenizer: request.tokenizer,
            promptIds: request.promptIDs, config: request.configuration,
            context: request.context, scratch: scratch,
            prefillConfig: request.prefillConfiguration,
            // The variant's start enum is its own copy of the promoted shape.
            start: {
                switch request.start {
                case .reset: return .reset
                case .resume(let cached): return .resume(cachedPromptTokens: cached)
                }
            }(),
            slot: request.slot, checkpointPositions: request.checkpointPositions,
            onPrefillCheckpoint: request.onPrefillCheckpoint, shouldStop: request.shouldStop,
            onProgress: { progress in
                switch progress {
                case .prefill(let done, let total):
                    request.onProgress(.prefill(done: done, total: total))
                case .token(let index, let id, let delta):
                    request.onProgress(.token(index: index, id: id, delta: delta))
                case .tail(let text):
                    request.onProgress(.tail(text))
                }
            })
        return TinyTitanCore.RawDecodeResult(
            prefillTokens: result.prefillTokens, cachedPromptTokens: result.cachedPromptTokens,
            computedPrefillTokens: result.computedPrefillTokens,
            prefillSeconds: result.prefillSeconds, newTokens: result.newTokens,
            decodeSeconds: result.decodeSeconds, reason: result.reason,
            kvPosition: result.kvPosition, kvBackedTokenIDs: result.kvBackedTokenIDs,
            uncommittedBoundaryTokenIDs: result.uncommittedBoundaryTokenIDs)
    }

    /// KV rows plus the QSA indexer's raw/pooled keys, at the context the
    /// session was asked for. The KV manager's own worst-case formula is used
    /// rather than a copy of its layout, so a storage change cannot leave this
    /// budget quietly wrong.
    static func contextCacheBytes(
        arch: ArchConfig, options: SessionBuildOptions, prefillChunk: Int
    ) -> Int {
        let kv = KVCacheManager.worstCaseBytes(
            config: arch, maxContext: options.maxContext,
            precision: options.kvCachePrecision, slots: options.slots,
            fp16RingEnabled: true, slidingWindow: arch.slidingWindow,
            maxPrefillChunkTokens: prefillChunk,
            windowTokens: options.hostKVWindowTokens)
        let host =
            options.hostKVWindowTokens == nil
            ? 0
            : KVCacheManager.worstCaseHostArenaBytes(
                config: arch, maxContext: options.maxContext,
                precision: options.kvCachePrecision, slots: options.slots)
        return kv + host + indexerCacheBytes(arch: arch, maxContext: options.maxContext)
    }

    /// The QSA indexer keeps one raw key row per token and one pooled row per
    /// `compressRatio` tokens, per full-attention layer, in fp16. Its scores
    /// are fp32 and its selection is one byte per token.
    static func indexerCacheBytes(arch: ArchConfig, maxContext: Int) -> Int {
        guard arch.sparseIndexer.enabled else { return 0 }
        let layers = arch.fullAttentionLayerMask.filter { $0 == 1 }.count
        let f16 = MemoryLayout<Float16>.stride
        let pooledRows = maxContext / max(1, arch.sparseIndexer.compressRatio) + 1
        let raw = layers * maxContext * arch.sparseIndexer.headDim * f16
        let pooled = layers * pooledRows * arch.sparseIndexer.headDim * f16
        let scores = layers * pooledRows * MemoryLayout<Float>.stride
        let selection = layers * maxContext
        return raw + pooled + scores + selection
    }
}

import Foundation
import Metal
import TinyTitanCore
import TinyTitanPluginAPI

/// Reference-only Qwen 3.8 Flash Next 8-bit REST route restored from TT history.
/// The probe accepts only the exact SSDAI identity; MTP and all other families are refused.
public enum Qwen38FlashNextPlugin: EnginePlugin {
    public static let pluginID = "ai.tinytitan.qwen3.8-flash-next-8bitrest"
    public static let protocolVersion = ProtocolVersion.current
    public static let displayName = "Qwen 3.8 Flash Next 8-bit REST (reference only)"

    /// The historical 8-bit profile uses 40 slots as its no-paging middle;
    /// the resolved load plan replaces this when the session supplies a count.
    static let defaultStreamingSlots = 40

    public static func probe(_ install: InstallProbe) -> MatchStrength? {
        guard let manifest = install.manifest, let quant = manifest.quant,
            let identity = try? ManifestReader.peekIdentity(directoryURL: install.directory),
            identity.family == .qwen38flash,
            identity.modelID == "qwen3.8-flash-next-8bitrest",
            quant.routedExpert.weightBits == 4,
            quant.embedding.weightBits == 8, quant.attention.weightBits == 8,
            quant.router.weightBits == 8, quant.sharedExpert.weightBits == 8
        else { return nil }
        return .exact
    }

    public static func parameters(for install: InstallProbe) -> ParameterSupport {
        ParameterSupport(
            multiTokenPrediction: .refused(
                reason: "the reference Qwen 3.8 route does not enable MTP"))
    }

    public static func reasoningControl(for install: InstallProbe) -> ReasoningControl? {
        coreControl(ModelFamily.qwen38flash.reasoningControl)
    }

    public static func chatDialect(for install: InstallProbe) -> (any ChatDialect)? {
        ChatMLDialect()
    }

    static func coreControl(_ control: ModelReasoningControl) -> ReasoningControl {
        switch control {
        case .binaryThinking:
            .binaryThinking
        case .thinkingWithEffortLevels(let defaultEffort, let supported):
            .thinkingWithEffortLevels(defaultEffort: defaultEffort, supported: supported)
        case .effortOnly(let defaultEffort, let supported):
            .effortOnly(defaultEffort: defaultEffort, supported: supported)
        }
    }

    /// lint:allow-long one factory literal: every stage is a short closure over
    /// this target's own types; splitting them would only move the list.
    public static func engineFactory(host: HostServices) -> EngineFactory {
        EngineFactory(
            makeContext: { device in try MetalContext.runtimeDefault(device: device) },
            prepareLoad: { options in try plan(options, host: host) },
            metadata: { directory in try metadata(directory) },
            identity: { directory in try hostIdentity(directory) },
            validateReasoning: { metadata, thinking, effort in
                let family = ModelFamily(rawValue: metadata.family) ?? .qwen38flash
                try family.validateReasoning(thinkingMode: thinking, effort: effort)
            },
            resolveArchitecture: { directory in
                try ArchConfig.resolved(
                    forFamily: try ManifestReader.peekFamily(directoryURL: directory),
                    directoryURL: directory)
            },
            preview: { directory, chunk in try preview(directory, requestedChunk: chunk) },
            readManifest: { directory, arch in
                try ManifestReader.load(directoryURL: directory, expecting: arch)
            },
            buildModel: { directory, arch, context in
                try loadModel(directory, arch, context, slots: nil)
            },
            // The session's resolved slot count (profile default, --ram-budget or
            // --expert-cache-slots) reaches the model here; the environment
            // override stays the operator's last word.
            buildModelWithSlots: { directory, arch, context, slots in
                try loadModel(directory, arch, context, slots: slots)
            },
            buildRunner: { model, options in
                guard let model = model as? Model, let context = options.context else {
                    throw MetalError.invalidState(
                        "the Qwen 3.8 runner requires its model and a Metal context")
                }
                let runtime = try runnerRuntime(from: options.engineConfiguration)
                return try RealForwardRunner(
                    model: model, context: context, maxContext: options.maxContext,
                    slots: options.slots, runtimeConfiguration: runtime)
            },
            makeScratch: { context, vocabulary, softcap in
                TinyTitanCore.RawCompletionScratch(
                    payload: try RawCompletionScratch(
                        context: context, vocab: vocabulary, logitSoftcap: softcap))
            },
            runRawCompletion: { request in try await runCompletion(request) })
    }

    static func runnerRuntime(from configuration: Any?) throws -> RuntimeConfiguration {
        guard let runtime = configuration as? RuntimeConfiguration else {
            throw MetalError.invalidState("the Qwen 3.8 runner requires its planned runtime")
        }
        return try RuntimeConfiguration(
            forceLogitsHead: true,
            decodeExpertExecution: runtime.decodeExpertExecution,
            expertIOSynchronization: runtime.expertIOSynchronization,
            expertIOSubmission: runtime.expertIOSubmission,
            expertIOTimeline: runtime.expertIOTimeline,
            kvCachePrecision: runtime.kvCachePrecision)
    }

    static func loadModel(
        _ directory: URL, _ arch: ArchConfig, _ context: MetalContext?, slots: Int?
    ) throws -> any EngineModel {
        guard let context else {
            throw MetalError.invalidState("the Qwen 3.8 engine requires Metal")
        }
        let requested =
            ProcessInfo.processInfo.environment["TINYTITAN_EXPERT_CACHE_SLOTS"]
            .flatMap(Int.init) ?? slots ?? defaultStreamingSlots
        return try Model.load(
            directoryURL: directory, device: context.device, expecting: arch,
            streamingMode: .pread(slotCount: requested))
    }

    static func metadata(_ directory: URL) throws -> EngineModelMetadata {
        let identity = try ManifestReader.peekIdentity(directoryURL: directory)
        let sampling = ModelProfile.resolve(identity: identity).sampling
        return EngineModelMetadata(
            modelID: identity.modelID, family: identity.family.rawValue,
            weightBits: identity.weightBits,
            sampling: SamplingProfile(
                temperature: sampling.temperature, topK: sampling.topK, topP: sampling.topP,
                minP: sampling.minP, presencePenalty: sampling.presencePenalty, thinking: nil),
            reasoningControl: coreControl(identity.family.reasoningControl))
    }

    static func hostIdentity(_ directory: URL) throws -> ModelIdentity {
        let identity = try ManifestReader.peekIdentity(directoryURL: directory)
        let sampling = ModelProfile.resolve(identity: identity).sampling
        return ModelIdentity(
            modelID: identity.modelID,
            catalogID: "qwen3.8-flash-next_8-Bit",
            displayName: displayName,
            family: identity.family.rawValue,
            weightBits: identity.weightBits,
            sampling: SamplingProfile(
                temperature: sampling.temperature, topK: sampling.topK, topP: sampling.topP,
                minP: sampling.minP, presencePenalty: sampling.presencePenalty, thinking: nil),
            reasoningControl: coreControl(identity.family.reasoningControl),
            contextLimit: 262_144)
    }

    static func preview(_ directory: URL, requestedChunk: Int?) throws -> EngineSessionPreview {
        let identity = try ManifestReader.peekIdentity(directoryURL: directory)
        let chunk =
            requestedChunk
            ?? ModelProfile.resolve(identity: identity).prefillChunkTokens
            ?? RuntimeConfiguration.qwenLongPrefillChunkTokens
        return EngineSessionPreview(
            modelID: "qwen3.8-flash-next_8-Bit", prefillChunkTokens: chunk)
    }
}

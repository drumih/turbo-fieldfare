import Foundation
import Metal
import TinyTitanCore
import TinyTitanPluginAPI

/// Qwen 4 35B-A3B (pinned checkpoint `Qwen/Qwen4-35B-A3B` @ `c06f0c19`), served
/// from its own verified `.ssdai` install: routed experts 4-bit, every other
/// weight at the checkpoint's own bf16, the n-gram table at fp16. MTP is
/// refused: drafting is out of the shipped paths (Project-Tracker, "Withdrawn
/// scope").
public enum Qwen4Flash35BPlugin: EnginePlugin {
    public static let pluginID = "ai.tinytitan.qwen4-35b-a3b-4e16r"
    public static let protocolVersion = ProtocolVersion.current
    public static let displayName = "Qwen 4 35B-A3B 4E-16R"

    /// The family's streaming middle while no install exists to tune one;
    /// the resolved load plan replaces this when the session supplies a count.
    static let defaultStreamingSlots = 40

    /// Every dense role this recipe keeps at bf16. The manifest records them in
    /// `promoted`, because a width is a packing and bf16 has none; a build
    /// missing one of these is the 8-bit-rest install or a mixed snapshot, and
    /// probing it as this route would hand the loader a slot width the payload
    /// does not have.
    /// `lm_head` is deliberately absent: the checkpoint's head sits at the
    /// archive root (`lm_head.weight`), which the repacker does not treat as a
    /// slot-described role, and `Model.lmHeadWeightBits` resolves it from the
    /// tensor's own dtype. Every role that *is* slot-described must be listed.
    private static let promotedRoles = [
        "embed_tokens", "self_attn.q_proj", "self_attn.k_proj",
        "self_attn.v_proj", "self_attn.o_proj", "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z", "linear_attn.in_proj_a",
        "linear_attn.in_proj_b", "linear_attn.out_proj", "mlp.gate",
        "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
    ]

    public static func probe(_ install: InstallProbe) -> MatchStrength? {
        guard let manifest = install.manifest, let quant = manifest.quant,
            let identity = try? ManifestReader.peekIdentity(directoryURL: install.directory),
            identity.family == .qwen4flash,
            identity.modelID == "qwen4-35b-a3b-4e16r",
            quant.routedExpert.weightBits == 4,
            promotedRoles.allSatisfy({ role in
                manifest.quantPromoted.contains { $0.hasSuffix(role) }
            })
        else { return nil }
        return .exact
    }

    public static func parameters(for install: InstallProbe) -> ParameterSupport {
        ParameterSupport(
            multiTokenPrediction: .refused(
                reason: "the Qwen 4 35B route does not enable MTP"),
            imageInput: .supported,
            videoInput: .supported,
            pdfInput: .supported)
    }

    public static func reasoningControl(for install: InstallProbe) -> ReasoningControl? {
        coreControl(ModelFamily.qwen4flash.reasoningControl)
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
                let family = ModelFamily(rawValue: metadata.family) ?? .qwen4flash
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
                        "the Qwen 4 35B runner requires its model and a Metal context")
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
            runRawCompletion: { request in try await runCompletion(request) },
            visionIsAvailable: { directory in
                Qwen4VisionEncoder.isAvailable(in: directory)
            },
            encodeImage: { directory, data in
                try Qwen4VisionEncoder.encode(image: data, install: directory)
            },
            imagePadToken: "<|image_pad|>",
            encodeVideo: { directory, data in
                try await Qwen4VideoEncoder.encode(video: data, install: directory)
            },
            videoPadToken: "<|video_pad|>")
    }

    static func runnerRuntime(from configuration: Any?) throws -> RuntimeConfiguration {
        guard let runtime = configuration as? RuntimeConfiguration else {
            throw MetalError.invalidState("the Qwen 4 35B runner requires its planned runtime")
        }
        // The planned runtime carries every sized field the runner allocates
        // from -- most importantly `prefillChunkTokens`, which sizes the PLE
        // and hyper-connection row buffers. Rebuilding it here silently reset
        // that to the 128-token default while the session advertised 2048.
        return runtime
    }

    static func loadModel(
        _ directory: URL, _ arch: ArchConfig, _ context: MetalContext?, slots: Int?
    ) throws -> any EngineModel {
        guard let context else {
            throw MetalError.invalidState("the Qwen 4 35B engine requires Metal")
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
        let profile = ModelProfile.resolve(identity: identity)
        return EngineModelMetadata(
            modelID: identity.modelID, family: identity.family.rawValue,
            weightBits: identity.weightBits,
            sampling: samplingProfile(profile),
            reasoningControl: coreControl(identity.family.reasoningControl))
    }

    static func hostIdentity(_ directory: URL) throws -> ModelIdentity {
        let identity = try ManifestReader.peekIdentity(directoryURL: directory)
        let profile = ModelProfile.resolve(identity: identity)
        return ModelIdentity(
            modelID: identity.modelID,
            catalogID: "qwen4-35b-a3b_4E16R",
            displayName: displayName,
            family: identity.family.rawValue,
            weightBits: identity.weightBits,
            sampling: samplingProfile(profile),
            reasoningControl: coreControl(identity.family.reasoningControl),
            contextLimit: 1_048_576)
    }

    /// The card's two sampling rows, in the one shape a front end reads.
    ///
    /// `SamplingProfile`'s own fields are the non-thinking (instruct) row, and
    /// `thinking` carries the row a request uses while thinking. The card
    /// publishes both, and thinking is its default, so `enabledByDefault` is
    /// true. A request that turns thinking off therefore samples
    /// 0.7 / top-p 0.80 / presence 1.5, and one that leaves it on samples
    /// 1.0 / top-p 0.95 / presence 0 — without a second model load.
    static func samplingProfile(_ profile: ModelProfile) -> SamplingProfile {
        let thinking = profile.sampling
        let instruct = GenerationDefaults.qwen4Instruct
        return SamplingProfile(
            temperature: instruct.temperature, topK: instruct.topK,
            topP: instruct.topP, minP: instruct.minP,
            presencePenalty: instruct.presencePenalty,
            thinking: ThinkingDefaults(
                enabledByDefault: true,
                temperature: thinking.temperature, topK: thinking.topK,
                topP: thinking.topP, presencePenalty: thinking.presencePenalty))
    }

    static func preview(_ directory: URL, requestedChunk: Int?) throws -> EngineSessionPreview {
        let identity = try ManifestReader.peekIdentity(directoryURL: directory)
        let chunk =
            requestedChunk
            ?? ModelProfile.resolve(identity: identity).prefillChunkTokens
            ?? RuntimeConfiguration.qwenLongPrefillChunkTokens
        return EngineSessionPreview(
            modelID: "qwen4-35b-a3b_4E16R", prefillChunkTokens: chunk)
    }
}

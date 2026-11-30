import Foundation

public enum GoldenCaptureError: Error, Equatable, CustomStringConvertible {
    case emptyPrompt
    case invalidTokenID(String)
    case invalidManifest(String)
    case invalidPositionSet(String)

    public var description: String {
        switch self {
        case .emptyPrompt: "capture needs at least one prompt token ID"
        case .invalidTokenID(let value): "invalid ordered token ID: \(value)"
        case .invalidManifest(let detail): "invalid golden capture manifest: \(detail)"
        case .invalidPositionSet(let detail): "invalid activation position set: \(detail)"
        }
    }
}

public struct GoldenCaptureConfiguration: Codable, Equatable, Sendable {
    public var maxNewTokens: Int
    public var temperature: Double
    public var topK: Int?
    public var topP: Double?
    public var repetitionPenalty: Double
    public var presencePenalty: Double
    public var seed: UInt64?
    public var stopStrings: [String]

    public init(
        maxNewTokens: Int, temperature: Double, topK: Int?, topP: Double?,
        repetitionPenalty: Double, presencePenalty: Double, seed: UInt64?,
        stopStrings: [String]
    ) {
        self.maxNewTokens = maxNewTokens
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.repetitionPenalty = repetitionPenalty
        self.presencePenalty = presencePenalty
        self.seed = seed
        self.stopStrings = stopStrings
    }

    enum CodingKeys: String, CodingKey {
        case maxNewTokens = "max_new_tokens"
        case temperature, topK = "top_k", topP = "top_p"
        case repetitionPenalty = "repetition_penalty"
        case presencePenalty = "presence_penalty"
        case seed, stopStrings = "stop_strings"
    }
}

public struct GoldenCaptureRuntimeConfiguration: Codable, Equatable, Sendable {
    public var contextWindow: Int
    public var prefillChunk: String?
    public var kvCacheBits: Int
    public var ropeScaling: String
    public var thinkingMode: String
    public var reasoningEffort: String?
    public var captureLayerLimit: Int?
    public var captureAllLayers: Bool
    public var qsaBudget: Int?
    public var qsaGPUSelect: String?

    public init(
        contextWindow: Int, prefillChunk: String?, kvCacheBits: Int,
        ropeScaling: String, thinkingMode: String, reasoningEffort: String?,
        captureLayerLimit: Int?, captureAllLayers: Bool,
        qsaBudget: Int?, qsaGPUSelect: String?
    ) {
        self.contextWindow = contextWindow
        self.prefillChunk = prefillChunk
        self.kvCacheBits = kvCacheBits
        self.ropeScaling = ropeScaling
        self.thinkingMode = thinkingMode
        self.reasoningEffort = reasoningEffort
        self.captureLayerLimit = captureLayerLimit
        self.captureAllLayers = captureAllLayers
        self.qsaBudget = qsaBudget
        self.qsaGPUSelect = qsaGPUSelect
    }

    enum CodingKeys: String, CodingKey {
        case contextWindow = "context_window", prefillChunk = "prefill_chunk"
        case kvCacheBits = "kv_cache_bits", ropeScaling = "rope_scaling"
        case thinkingMode = "thinking_mode", reasoningEffort = "reasoning_effort"
        case captureLayerLimit = "capture_layer_limit"
        case captureAllLayers = "capture_all_layers"
        case qsaBudget = "qsa_budget", qsaGPUSelect = "qsa_gpu_select"
    }
}

public struct GoldenCaptureProvenance: Codable, Equatable, Sendable {
    public var engine: String
    public var sourceRevision: String
    public var modelID: String
    public var modelPath: String

    public init(engine: String, sourceRevision: String, modelID: String, modelPath: String) {
        self.engine = engine
        self.sourceRevision = sourceRevision
        self.modelID = modelID
        self.modelPath = modelPath
    }

    enum CodingKeys: String, CodingKey {
        case engine, sourceRevision = "source_revision", modelID = "model_id"
        case modelPath = "model_path"
    }
}

public struct GoldenCaptureManifest: Codable, Equatable, Sendable {
    public static let currentSchemaVersion = 1

    public var schemaVersion = Self.currentSchemaVersion
    public var promptTokenIDs: [Int32]
    public var generatedTokenIDs: [Int32]
    public var generatedTokenCount: Int
    public var stopReason: String
    public var stopPosition: Int?
    public var activationPositions: [Int]
    public var configuration: GoldenCaptureConfiguration
    public var runtime: GoldenCaptureRuntimeConfiguration
    public var provenance: GoldenCaptureProvenance

    public init(
        promptTokenIDs: [Int32], generatedTokenIDs: [Int32], stopReason: String,
        activationPositions: [Int], configuration: GoldenCaptureConfiguration,
        runtime: GoldenCaptureRuntimeConfiguration,
        provenance: GoldenCaptureProvenance
    ) {
        self.promptTokenIDs = promptTokenIDs
        self.generatedTokenIDs = generatedTokenIDs
        self.generatedTokenCount = generatedTokenIDs.count
        self.stopReason = stopReason
        self.stopPosition =
            generatedTokenIDs.isEmpty
            ? nil : promptTokenIDs.count + generatedTokenIDs.count - 1
        self.activationPositions = activationPositions
        self.configuration = configuration
        self.runtime = runtime
        self.provenance = provenance
    }

    public static func parseOrderedTokenIDs(_ raw: String) throws -> [Int32] {
        guard !raw.isEmpty else { throw GoldenCaptureError.emptyPrompt }
        return try raw.split(separator: ",", omittingEmptySubsequences: false).map { field in
            guard !field.isEmpty, let id = Int32(field), id >= 0 else {
                throw GoldenCaptureError.invalidTokenID(String(field))
            }
            return id
        }
    }

    public func validate() throws {
        guard schemaVersion == Self.currentSchemaVersion else {
            throw GoldenCaptureError.invalidManifest("unsupported schema_version \(schemaVersion)")
        }
        guard !promptTokenIDs.isEmpty else { throw GoldenCaptureError.emptyPrompt }
        guard promptTokenIDs.allSatisfy({ $0 >= 0 }),
            generatedTokenIDs.allSatisfy({ $0 >= 0 })
        else {
            throw GoldenCaptureError.invalidManifest("token IDs must be non-negative")
        }
        guard generatedTokenCount == generatedTokenIDs.count else {
            throw GoldenCaptureError.invalidManifest("generated_token_count does not match IDs")
        }
        let expectedStop =
            generatedTokenIDs.isEmpty
            ? nil : promptTokenIDs.count + generatedTokenIDs.count - 1
        guard stopPosition == expectedStop else {
            throw GoldenCaptureError.invalidManifest("stop_position does not match token counts")
        }
        guard activationPositions == Array(Set(activationPositions)).sorted(),
            activationPositions.allSatisfy({ $0 >= 0 })
        else {
            throw GoldenCaptureError.invalidManifest(
                "activation_positions must be sorted, unique and non-negative")
        }
        let knownReasons: Set<String> = [
            "eos", "endOfTurn", "maxTokens", "stopString", "toolCalls", "external",
        ]
        guard knownReasons.contains(stopReason) else {
            throw GoldenCaptureError.invalidManifest("unknown stop_reason \(stopReason)")
        }
        guard provenance.engine == "TinyTitan", !provenance.sourceRevision.isEmpty,
            !provenance.modelID.isEmpty, !provenance.modelPath.isEmpty
        else {
            throw GoldenCaptureError.invalidManifest("incomplete provenance")
        }
    }

    public func write(to url: URL) throws {
        try validate()
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(self)
        try data.write(to: url, options: .atomic)
    }

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version", promptTokenIDs = "prompt_token_ids"
        case generatedTokenIDs = "generated_token_ids"
        case generatedTokenCount = "generated_token_count"
        case stopReason = "stop_reason", stopPosition = "stop_position"
        case activationPositions = "activation_positions", configuration, runtime, provenance
    }
}

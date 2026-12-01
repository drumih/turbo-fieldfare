import Foundation

public enum GoldenCaptureError: Error, Equatable, CustomStringConvertible {
    case emptyPrompt
    case invalidTokenID(String)
    case invalidManifest(String)
    case invalidPositionSet(String)
    case missingCaptureData(String)
    case captureBudgetExhausted(path: String, requested: Int, remaining: Int)

    public var description: String {
        switch self {
        case .emptyPrompt: "capture needs at least one prompt token ID"
        case .invalidTokenID(let value): "invalid ordered token ID: \(value)"
        case .invalidManifest(let detail): "invalid golden capture manifest: \(detail)"
        case .invalidPositionSet(let detail): "invalid activation position set: \(detail)"
        case .missingCaptureData(let detail): "missing golden capture data: \(detail)"
        case .captureBudgetExhausted(let path, let requested, let remaining):
            "golden capture budget exhausted writing \(path): \(requested) bytes requested, \(remaining) remain"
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
    public var sequentialHCPrefill: Bool
    public var captureByteBudget: Int?

    public init(
        contextWindow: Int, prefillChunk: String?, kvCacheBits: Int,
        ropeScaling: String, thinkingMode: String, reasoningEffort: String?,
        captureLayerLimit: Int?, captureAllLayers: Bool,
        qsaBudget: Int?, qsaGPUSelect: String?,
        sequentialHCPrefill: Bool = false, captureByteBudget: Int? = nil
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
        self.sequentialHCPrefill = sequentialHCPrefill
        self.captureByteBudget = captureByteBudget
    }

    enum CodingKeys: String, CodingKey {
        case contextWindow = "context_window", prefillChunk = "prefill_chunk"
        case kvCacheBits = "kv_cache_bits", ropeScaling = "rope_scaling"
        case thinkingMode = "thinking_mode", reasoningEffort = "reasoning_effort"
        case captureLayerLimit = "capture_layer_limit"
        case captureAllLayers = "capture_all_layers"
        case qsaBudget = "qsa_budget", qsaGPUSelect = "qsa_gpu_select"
        case sequentialHCPrefill = "sequential_hc_prefill"
        case captureByteBudget = "capture_byte_budget"
    }
}

public struct GoldenCaptureProvenance: Codable, Equatable, Sendable {
    public var engine: String
    public var sourceRevision: String
    public var modelID: String
    public var modelPath: String
    public var sourceSnapshotHash: String?
    public var installManifestSHA256: String?

    public init(
        engine: String, sourceRevision: String, modelID: String, modelPath: String,
        sourceSnapshotHash: String? = nil, installManifestSHA256: String? = nil
    ) {
        self.engine = engine
        self.sourceRevision = sourceRevision
        self.modelID = modelID
        self.modelPath = modelPath
        self.sourceSnapshotHash = sourceSnapshotHash
        self.installManifestSHA256 = installManifestSHA256
    }

    enum CodingKeys: String, CodingKey {
        case engine, sourceRevision = "source_revision", modelID = "model_id"
        case modelPath = "model_path", sourceSnapshotHash = "source_snapshot_hash"
        case installManifestSHA256 = "install_manifest_sha256"
    }
}

private struct GoldenCaptureRunIdentity: Decodable {
    let runID: String

    enum CodingKeys: String, CodingKey { case runID = "run_id" }
}

private struct GoldenCaptureDecisionRecord: Decodable {
    struct Layer: Decodable { let layer: Int }
    struct PLE: Decodable {
        let inputTokenID: Int32
        let rowIDs: [UInt32]

        enum CodingKeys: String, CodingKey {
            case inputTokenID = "input_token_id", rowIDs = "row_ids"
        }
    }

    let runID: String
    let position: Int
    let inputTokenID: Int32
    let routes: [Layer]
    let qsa: [Layer]
    let ple: PLE?

    enum CodingKeys: String, CodingKey {
        case runID = "run_id", position, inputTokenID = "input_token_id"
        case routes, qsa, ple
    }
}

public struct GoldenCaptureArtifact: Codable, Equatable, Sendable {
    public var relativePath: String
    public var byteCount: UInt64
    public var sha256: String

    public init(relativePath: String, byteCount: UInt64, sha256: String) {
        self.relativePath = relativePath
        self.byteCount = byteCount
        self.sha256 = sha256
    }

    enum CodingKeys: String, CodingKey {
        case relativePath = "relative_path", byteCount = "byte_count", sha256
    }

    public static func freeze(
        root: URL, requiredPositions: [Int], requiredDecisionPositions: [Int] = [],
        qsaLayers: [Int] = [], routerLayers: [Int] = [], pleLayers: [Int] = [],
        moeGateUpLayers: [Int] = [], moeGateUpSlots: Int = 0
    ) throws -> [GoldenCaptureArtifact] {
        guard moeGateUpLayers.isEmpty ? moeGateUpSlots == 0 : moeGateUpSlots > 0 else {
            throw GoldenCaptureError.invalidManifest("invalid raw gate/up slot coverage")
        }
        let identityData = try BoundedMetadataRead.read(
            fileAt: root.appendingPathComponent("capture-run.json"), maxBytes: 4_096)
        let identity = try JSONDecoder().decode(
            GoldenCaptureRunIdentity.self, from: identityData)
        guard !identity.runID.isEmpty else {
            throw GoldenCaptureError.missingCaptureData("empty capture run identity")
        }
        for position in Set(requiredDecisionPositions).union(requiredPositions).sorted() {
            let decisionURL = root.appendingPathComponent("pos\(position)/decisions.json")
            try requireFile(decisionURL)
            let decisionData = try BoundedMetadataRead.read(
                fileAt: decisionURL, maxBytes: 16 * 1_024 * 1_024)
            let decision = try JSONDecoder().decode(
                GoldenCaptureDecisionRecord.self, from: decisionData)
            guard decision.runID == identity.runID, decision.position == position,
                decision.inputTokenID >= 0,
                decision.routes.map(\.layer) == routerLayers,
                decision.qsa.map(\.layer) == qsaLayers
            else {
                throw GoldenCaptureError.missingCaptureData(
                    "decision identity or layer coverage at position \(position)")
            }
            if !pleLayers.isEmpty {
                guard let ple = decision.ple, ple.inputTokenID == decision.inputTokenID,
                    !ple.rowIDs.isEmpty
                else {
                    throw GoldenCaptureError.missingCaptureData(
                        "PLE decision at position \(position)")
                }
            }
        }
        for position in requiredPositions {
            let directory = root.appendingPathComponent("pos\(position)")
            try requireFile(directory.appendingPathComponent("token.txt"))
            for layer in qsaLayers {
                try requireFile(directory.appendingPathComponent("qsa_layer\(layer).json"))
            }
            for layer in routerLayers {
                for ext in ["u32", "f16", "f32"] {
                    try requireFile(
                        directory.appendingPathComponent("router_layer\(layer).\(ext)"))
                }
            }
            if !pleLayers.isEmpty {
                try requireFile(directory.appendingPathComponent("ple.json"))
            }
            for layer in moeGateUpLayers {
                for slot in 0..<moeGateUpSlots {
                    for kind in ["gate", "up"] {
                        try requireFile(
                            directory.appendingPathComponent(
                                "moe_layer\(layer)_slot\(slot)_\(kind).f32"))
                    }
                }
            }
        }
        guard
            let enumerator = FileManager.default.enumerator(
                at: root, includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles])
        else {
            throw GoldenCaptureError.missingCaptureData("cannot enumerate \(root.path)")
        }
        var artifacts: [GoldenCaptureArtifact] = []
        for case let url as URL in enumerator {
            guard try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
                continue
            }
            let relative = String(url.path.dropFirst(root.path.count + 1))
            if relative == "manifest.json" { continue }
            let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize
            guard let size else {
                throw GoldenCaptureError.missingCaptureData("missing size for \(relative)")
            }
            artifacts.append(
                GoldenCaptureArtifact(
                    relativePath: relative, byteCount: UInt64(size),
                    sha256: try Sha256Verifier.hashFile(at: url)))
        }
        return artifacts.sorted { $0.relativePath < $1.relativePath }
    }

    private static func requireFile(_ url: URL) throws {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory),
            !isDirectory.boolValue
        else {
            throw GoldenCaptureError.missingCaptureData(url.path)
        }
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
    public var artifacts: [GoldenCaptureArtifact]

    public init(
        promptTokenIDs: [Int32], generatedTokenIDs: [Int32], stopReason: String,
        activationPositions: [Int], configuration: GoldenCaptureConfiguration,
        runtime: GoldenCaptureRuntimeConfiguration,
        provenance: GoldenCaptureProvenance,
        artifacts: [GoldenCaptureArtifact] = []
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
        self.artifacts = artifacts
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
        try writeValidated(to: url)
    }

    public func writeFrozen(to url: URL) throws {
        try validate()
        guard let snapshot = provenance.sourceSnapshotHash,
            let manifestHash = provenance.installManifestSHA256,
            Self.isSHA256(snapshot.replacingOccurrences(of: "sha256:", with: "")),
            Self.isSHA256(manifestHash)
        else {
            throw GoldenCaptureError.invalidManifest(
                "frozen capture requires source and install hashes")
        }
        guard artifacts.map(\.relativePath) == artifacts.map(\.relativePath).sorted(),
            Set(artifacts.map(\.relativePath)).count == artifacts.count,
            artifacts.allSatisfy({
                !$0.relativePath.isEmpty && !$0.relativePath.hasPrefix("/")
                    && !$0.relativePath.split(separator: "/").contains("..")
                    && Self.isSHA256($0.sha256)
            })
        else {
            throw GoldenCaptureError.invalidManifest("invalid frozen artifact list")
        }
        try writeValidated(to: url)
    }

    private func writeValidated(to url: URL) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(self)
        try data.write(to: url, options: .atomic)
    }

    private static func isSHA256(_ value: String) -> Bool {
        value.count == 64 && value.allSatisfy { $0.isHexDigit }
    }

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version", promptTokenIDs = "prompt_token_ids"
        case generatedTokenIDs = "generated_token_ids"
        case generatedTokenCount = "generated_token_count"
        case stopReason = "stop_reason", stopPosition = "stop_position"
        case activationPositions = "activation_positions", configuration, runtime, provenance,
            artifacts
    }
}

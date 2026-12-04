import Foundation
import Testing
import TinyTitanCore
@testable import Qwen4_35B

/// The Qwen 4 35B-A3B checkpoint declares a native 1,048,576-token window.
/// The engine's own rung table is the thing a caller hits before any weights
/// load, so pin both sides: 1M is native, 2M requires YaRN, and a YaRN request
/// that does not actually extend the window is refused by name rather than
/// reaching `YaRNRoPEParameters`' target > original precondition.
@Suite("Qwen4 native context configuration")
struct Qwen4RuntimeConfigurationTests {
    @Test func oneMillionTokensIsNative() throws {
        let configuration = try RuntimeConfiguration(ropeScalingMode: .none)
        try configuration.validate(maxContext: 1_048_576)
        #expect(RuntimeConfiguration.nativeMaximumContextTokens == 1_048_576)
    }

    @Test func beyondOneMillionRequiresYaRN() throws {
        let configuration = try RuntimeConfiguration(ropeScalingMode: .none)
        #expect(throws: RuntimeConfigurationError.contextRequiresYaRN(2_097_152)) {
            try configuration.validate(maxContext: 2_097_152)
        }
    }

    @Test func yarnStillAcceptsATrueExtension() throws {
        let configuration = try RuntimeConfiguration(
            ropeScalingMode: .yarn, yarnContextTokens: 2_097_152)
        try configuration.validate(maxContext: 2_097_152)
        #expect(
            configuration.yarnContextTokens
                > RuntimeConfiguration.nativeMaximumContextTokens)
    }

    @Test func aYarnRungInsideTheNativeWindowSaysSo() {
        let error = RuntimeConfigurationError.yaRNNotNeeded(1_048_576)
        #expect(
            error.description.contains("within the native")
                && error.description.contains("--rope-scaling none"))
    }

    private func options(
        context: Int, precision: KVCachePrecision, hostWindow: Int? = nil
    ) -> SessionBuildOptions {
        SessionBuildOptions(
            context: nil, maxContext: context, slots: 1,
            promptCacheMaximumEntries: 1, promptCacheMemoryLimitBytes: 0,
            promptCacheDiskDirectory: nil, promptCacheDiskLimitBytes: 0,
            prefillChunkTokens: 4_096, kvCachePrecision: precision,
            hostKVWindowTokens: hostWindow, ropeScalingMode: .none,
            thinkingMode: .on, reasoningEffort: .high,
            expertCacheSlots: nil, expertCacheBudgetBytes: nil,
            mtpModelDirectory: nil, mtpMemoryMiB: 384)
    }

    /// The `--ram-budget` derivation subtracts the KV cache and the QSA
    /// indexer as well as the resident weights. At 1M those two are multiple
    /// gigabytes, so leaving them out would promise a 12G process that cannot
    /// exist.
    @Test func theContextCacheIsCountedAtOneMillionTokens() {
        let arch = ArchConfig.qwen4Flash
        let fourBit = Qwen4Flash35BPlugin.contextCacheBytes(
            arch: arch,
            options: options(context: 1_048_576, precision: .int4),
            prefillChunk: 4_096)
        let eightBit = Qwen4Flash35BPlugin.contextCacheBytes(
            arch: arch,
            options: options(context: 1_048_576, precision: .int8),
            prefillChunk: 4_096)
        // 10 full-attention layers x 2 KV heads x 256 dims x 2 tensors, plus
        // the 128-dim indexer's raw and pooled keys.
        #expect(fourBit > 7_000_000_000)
        #expect(eightBit > fourBit)
        #expect(eightBit > 13_000_000_000)
        // A 32K window is a rounding error beside a 1M one.
        let short = Qwen4Flash35BPlugin.contextCacheBytes(
            arch: arch,
            options: options(context: 32_768, precision: .int4),
            prefillChunk: 4_096)
        #expect(short < fourBit / 10)
    }

    @Test func theRunnerKeepsThePlannedPrefillChunk() throws {
        // The runner's PLE and hyper-connection buffers are sized from
        // `prefillChunkTokens`; a rebuilt configuration used the 128 default
        // while the session advertised 2048, and any prompt between the two
        // failed with "PLE prefill gather ... exceeds the 128-row buffer".
        let planned = try RuntimeConfiguration(prefillChunkTokens: 2_048)
        let runner = try Qwen4Flash35BPlugin.runnerRuntime(from: planned)
        #expect(runner.prefillChunkTokens == 2_048)
    }

    @Test func hostStreamingCountsTheArenaNotJustTheWindow() {
        let arch = ArchConfig.qwen4Flash
        let windowed = Qwen4Flash35BPlugin.contextCacheBytes(
            arch: arch,
            options: options(context: 1_048_576, precision: .int4, hostWindow: 32_768),
            prefillChunk: 4_096)
        let contiguous = Qwen4Flash35BPlugin.contextCacheBytes(
            arch: arch,
            options: options(context: 1_048_576, precision: .int4),
            prefillChunk: 4_096)
        // The host arena holds every row; the window is an extra copy in VRAM.
        #expect(windowed > contiguous)
    }
}

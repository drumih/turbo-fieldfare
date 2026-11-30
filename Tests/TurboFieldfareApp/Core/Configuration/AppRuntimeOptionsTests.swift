import Foundation
import Testing
import TurboFieldfare
@testable import TurboFieldfareAppCore

@Suite struct AppRuntimeOptionsTests {
    @Test func defaultsMatchProduction() throws {
        let options = AppRuntimeOptions()
        #expect(options.expertCacheSlots == 16)
        #expect(options.expertCachePolicy == .lfu)
        #expect(options.prefillEnabled)
        #expect(options.prefillChunkTokens == 128)
        #expect(options.rdadvisePolicy == .off)
        #expect(options.modelVerification == .fullSha256)

        let runtime = try options.resolvedRuntimeConfiguration(forceLogitsHead: false)
        #expect(runtime == .production)
        #expect(options.resultSummary ==
            "Cache 16 LFU, prefill 128, expert prefetch off, FP16 KV, RDADVISE off, full SHA-256")
    }

    @Test func everyPublicChoiceMapsToRuntime() throws {
        for slots in AppRuntimeOptions.allowedSlotCounts {
            let prefillEnabled =
                slots >= RuntimeConfiguration.minimumExpertCacheSlotsForChunkedPrefill
            let runtime = try AppRuntimeOptions(expertCacheSlots: slots,
                                               prefillEnabled: prefillEnabled)
                .resolvedRuntimeConfiguration(forceLogitsHead: false)
            #expect(runtime.expertCacheSlots == slots)
        }
        for chunk in AppRuntimeOptions.allowedPrefillChunkTokens {
            let runtime = try AppRuntimeOptions(prefillChunkTokens: chunk)
                .resolvedRuntimeConfiguration(forceLogitsHead: false)
            #expect(runtime.prefillConfig.chunkTokens == chunk)
        }
        for policy in AppRDAdvicePolicy.allCases {
            let runtime = try AppRuntimeOptions(rdadvisePolicy: policy)
                .resolvedRuntimeConfiguration(forceLogitsHead: false)
            #expect(runtime.rdadvisePolicy == policy.runtimeValue)
        }
    }

    @Test func runtimeAndTrustChoicesAreExplicit() throws {
        let options = AppRuntimeOptions(
            expertCacheSlots: 32,
            expertCachePolicy: .lru,
            prefillEnabled: false,
            prefillChunkTokens: 64,
            rdadvisePolicy: .adaptive,
            modelVerification: .trustedInstall)
        let runtime = try options.resolvedRuntimeConfiguration(forceLogitsHead: true)
        #expect(runtime.modelExpertCachePolicy == .lru)
        #expect(runtime.prefillConfig == .off)
        #expect(runtime.rdadvisePolicy == .adaptive)
        #expect(runtime.headPath == .logits)
        #expect(options.modelVerification.runtimeValue == .sizeCheckTrustedReceipt)
    }

    @Test func validationRejectsValuesOutsideClosedSets() {
        #expect(throws: AppInferenceError.self) {
            try AppRuntimeOptions(expertCacheSlots: 12).validate()
        }
        #expect(throws: AppInferenceError.self) {
            try AppRuntimeOptions(prefillChunkTokens: 96).validate()
        }
    }

    @Test func loadedRuntimeKeyTracksOnlyLoadTimeChoices() {
        let directory = URL(fileURLWithPath: "/tmp/model.gturbo")
        let base = AppRuntimeOptions()
        let baseline = AppLoadedRuntimeKey(
            modelDirectory: directory, maxContextTokens: 4096, options: base)

        var variants: [AppRuntimeOptions] = []
        var value = base
        value.expertCacheSlots = 24; variants.append(value)
        value = base; value.expertCachePolicy = .lru; variants.append(value)
        value = base; value.rdadvisePolicy = .bounded; variants.append(value)
        value = base; value.expertPrefetchEnabled.toggle(); variants.append(value)
        value = base; value.expertPrefetchGuess = .router; variants.append(value)
        value = base; value.expertPrefetchReadsPerLayer = 1; variants.append(value)
        value = base; value.modelVerification = .trustedInstall; variants.append(value)

        for variant in variants {
            #expect(AppLoadedRuntimeKey(
                modelDirectory: directory,
                maxContextTokens: 4096,
                options: variant) != baseline)
        }
        #expect(AppLoadedRuntimeKey(
            modelDirectory: directory,
            maxContextTokens: 4096,
            options: base,
            forceLogitsHead: true) != baseline)

        value = base; value.prefillEnabled = false
        #expect(AppLoadedRuntimeKey(
            modelDirectory: directory,
            maxContextTokens: 4096,
            options: value) == baseline)
        value = base; value.prefillChunkTokens = 64
        #expect(AppLoadedRuntimeKey(
            modelDirectory: directory,
            maxContextTokens: 4096,
            options: value) == baseline)
    }
    @Test func expertPrefetchGuessResolvesOnlyWhenPrefetchIsOn() throws {
        #expect(AppRuntimeOptions().expertPrefetchGuess == .fitted)
        let fitted = AppRuntimeOptions(expertPrefetchEnabled: true, expertPrefetchGuess: .fitted)
        #expect(try fitted.resolvedRuntimeConfiguration(forceLogitsHead: false).earlyExpertRead == .fitted)
        #expect(fitted.resultSummary.contains("expert prefetch fitted ×2"))
        let router = AppRuntimeOptions(expertPrefetchEnabled: true, expertPrefetchGuess: .router)
        #expect(try router.resolvedRuntimeConfiguration(forceLogitsHead: false).earlyExpertRead == .router)
        let fittedOff = AppRuntimeOptions(expertPrefetchEnabled: false, expertPrefetchGuess: .fitted)
        #expect(try fittedOff.resolvedRuntimeConfiguration(forceLogitsHead: false).earlyExpertRead == .off)
        #expect(fittedOff.resultSummary.contains("expert prefetch off"))
        let key = AppLoadedRuntimeKey(modelDirectory: URL(fileURLWithPath: "/tmp/m.gturbo"),
                                      maxContextTokens: 4096, options: fitted)
        #expect(key.options(prefillEnabled: true, prefillChunkTokens: 64).expertPrefetchGuess == .fitted)
    }

    @Test func expertPrefetchReadsDefaultToTwoAndReachTheRuntime() throws {
        #expect(AppRuntimeOptions().expertPrefetchReadsPerLayer == 2)
        #expect(AppRuntimeOptions.allowedExpertPrefetchReads == [1, 2])
        for reads in AppRuntimeOptions.allowedExpertPrefetchReads {
            let options = AppRuntimeOptions(expertPrefetchEnabled: true, expertPrefetchReadsPerLayer: reads)
            #expect(try options.resolvedRuntimeConfiguration(forceLogitsHead: false)
                .earlyExpertReadsPerLayer == reads)
            #expect(options.resultSummary.contains("expert prefetch fitted ×\(reads)"))
            let key = AppLoadedRuntimeKey(modelDirectory: URL(fileURLWithPath: "/tmp/m.gturbo"),
                                          maxContextTokens: 4096, options: options)
            #expect(key.options(prefillEnabled: true, prefillChunkTokens: 64)
                .expertPrefetchReadsPerLayer == reads)
        }
        for reads in [0, 3, 8] {
            #expect(throws: AppInferenceError.self) {
                try AppRuntimeOptions(expertPrefetchReadsPerLayer: reads).validate()
            }
        }
    }

    @Test func expertPrefetchResolvesExistingModeAndLoadedOptions() throws {
        let on = AppRuntimeOptions(expertPrefetchEnabled: true)
        #expect(!AppRuntimeOptions().expertPrefetchEnabled)
        let off = AppRuntimeOptions(expertPrefetchEnabled: false)
        #expect(on.expertPrefetchEnabled)
        #expect(on != off)
        #expect(try on.resolvedRuntimeConfiguration(forceLogitsHead: false).earlyExpertRead == .fitted)
        #expect(try off.resolvedRuntimeConfiguration(forceLogitsHead: true).earlyExpertRead == .off)
        let key = AppLoadedRuntimeKey(modelDirectory: URL(fileURLWithPath: "/tmp/m.gturbo"),
                                      maxContextTokens: 4096, options: off)
        let reconstructed = key.options(prefillEnabled: true, prefillChunkTokens: 64)
        #expect(!reconstructed.expertPrefetchEnabled)
        #expect(reconstructed.prefillEnabled)
        #expect(reconstructed.prefillChunkTokens == 64)
    }

    /// Refused at selection, not inside the first prefill chunk - which is
    /// after the model load and, on an image turn, after every attachment has
    /// already been encoded on the GPU.
    @Test func slotsBelowTheChunkedPrefillMinimumRequirePrefillOff() {
        let minimum = RuntimeConfiguration.minimumExpertCacheSlotsForChunkedPrefill
        for slots in AppRuntimeOptions.allowedSlotCounts where slots < minimum {
            #expect(throws: AppInferenceError.self) {
                try AppRuntimeOptions(expertCacheSlots: slots, prefillEnabled: true).validate()
            }
            #expect(throws: Never.self) {
                try AppRuntimeOptions(expertCacheSlots: slots, prefillEnabled: false).validate()
            }
        }
    }

}

import Testing
import TurboFieldfare
import TurboFieldfareAppCore
import TurboFieldfareDecodeProtocol
@testable import TurboFieldfareDecodeService

@Suite struct DecodeRuntimeOptionsTests {
    @Test func omittedPrefetchReachesServiceAsOff() throws {
        let app = try TurboFieldfareDecodeServiceMain.appRuntimeOptions(DecodeRuntimeOptions())
        #expect(try app.resolvedRuntimeConfiguration(forceLogitsHead: false).earlyExpertRead == .off)
    }

    @Test func serviceMapsExpertPrefetchGuessToRuntimeMode() throws {
        let wire = DecodeRuntimeOptions(expertPrefetchEnabled: true, expertPrefetchGuess: "fitted")
        let app = try TurboFieldfareDecodeServiceMain.appRuntimeOptions(wire)
        #expect(app.expertPrefetchGuess == .fitted)
        #expect(try app.resolvedRuntimeConfiguration(forceLogitsHead: false).earlyExpertRead == .fitted)
    }

    @Test func serviceMapsExpertPrefetchReadsToRuntime() throws {
        for reads in [1, 2] {
            let wire = DecodeRuntimeOptions(expertPrefetchEnabled: true, expertPrefetchReadsPerLayer: reads)
            let app = try TurboFieldfareDecodeServiceMain.appRuntimeOptions(wire)
            #expect(try app.resolvedRuntimeConfiguration(forceLogitsHead: false)
                .earlyExpertReadsPerLayer == reads)
        }
        #expect(throws: AppInferenceError.self) {
            try TurboFieldfareDecodeServiceMain.appRuntimeOptions(
                DecodeRuntimeOptions(expertPrefetchEnabled: true, expertPrefetchReadsPerLayer: 3))
        }
    }

    @Test func serviceRejectsUnknownExpertPrefetchGuess() {
        let wire = DecodeRuntimeOptions(expertPrefetchEnabled: true, expertPrefetchGuess: "oracle")
        #expect(throws: AppInferenceError.self) {
            try TurboFieldfareDecodeServiceMain.appRuntimeOptions(wire)
        }
    }

    @Test func serviceMapsExpertPrefetchToExistingRuntimeMode() throws {
        for enabled in [false, true] {
            let wire = DecodeRuntimeOptions(expertPrefetchEnabled: enabled)
            let app = try TurboFieldfareDecodeServiceMain.appRuntimeOptions(wire)
            #expect(app.expertPrefetchEnabled == enabled)
            let runtime = try app.resolvedRuntimeConfiguration(forceLogitsHead: false)
            #expect(runtime.earlyExpertRead == (enabled ? .fitted : .off))
        }
    }
}
